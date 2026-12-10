"""Counterfactual prediction, teacher distillation and visual trajectory alignment."""

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

from v5.artifacts import Artifacts
from v16.model import Dynamics, Wiring
from v16.train import measures, prediction_loss
from .data import NOVEL, SPLITS, VARIANTS, tokens
from .model import ALIGN, DISTILL, MODES, TEXT, Blueprint, Student

STRATEGIES = ("scratch", "joint", "pre", "frozen", "curriculum", "strict", "unrelated", "reason", "mlm")


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def merge(a, b):
    result = {}
    for key in a:
        left, right = a[key], b[key]
        if left.shape[1:] != right.shape[1:]:
            shape = [max(x, y) for x, y in zip(left.shape[1:], right.shape[1:])]
            left = np.pad(left, [(0, 0), *[(0, t-x) for t, x in zip(shape, left.shape[1:])]])
            right = np.pad(right, [(0, 0), *[(0, t-x) for t, x in zip(shape, right.shape[1:])]])
        result[key] = np.concatenate((left, right))
    return result


def add_verified_paraphrases(raw, cache, path):
    from .teacher_extras import verified

    records = json.loads(path.read_text())
    texts = []
    for rec in records:
        m, mu, text = rec["mass"], rec["friction"], rec["text"]
        if not verified(text, m, mu):
            continue
        only_friction = (raw["numeric"][..., 2:10] == 0).all(-1)
        available = ((raw["families"] % 2) == 0)[:, None]
        here = (np.isclose(raw["numeric"][..., 0], m) &
                np.isclose(raw["numeric"][..., 1], mu) & only_friction & available)
        if here.any():
            raw["text_id"][..., 1][here] = len(cache.tokens) + len(texts)
            texts.append(tokens(text))
    if not texts:
        raise ValueError("No verified Qwen paraphrases match a sensory training condition")
    cache.tokens = torch.cat((cache.tokens, torch.as_tensor(np.stack(texts), device=cache.tokens.device).long()))
    return len(texts)


def training_stats(raw, device):
    states = raw["future"].reshape(-1, 2)
    return tuple(torch.as_tensor(v, device=device, dtype=torch.float32) for v in (
        states.mean(0), states.std(0).clip(.05), max(1., raw["actions"].std()),
        raw["numeric"].mean((0, 1)), raw["numeric"].std((0, 1)).clip(.1),
    ))


class Data:
    def __init__(self, raw, stats, device):
        self.device = device
        # Keep byte frames compact while indexing counterfactual families on device.
        for key, value in raw.items():
            if key != "families":
                setattr(self, key, torch.as_tensor(value, device=device))
        self.actions = self.actions[:, 0] / stats[2]
        self.current = (self.current - stats[0]) / stats[1]
        self.future = (self.future - stats[0]) / stats[1]
        self.numeric = (self.numeric - stats[3]) / stats[4]
        self.text_id = self.text_id.long()
        self.env = self.env.long()
        self.edge = self.edge.long()

    def batch(self, r, styles, token_table, target_table, kind):
        ids = self.text_id[r, :, styles]
        text = token_table[ids]
        teacher = target_table[ids] if target_table is not None else None
        wire = Wiring(self.mass[r], self.edge[r], self.values[r], self.coupling[r], self.mask[r]) if kind == "C" else None
        return (self.images[r, 0].float() / 255, self.actions[r], text, self.numeric[r],
                teacher, self.current[r], self.future[r], self.env[r], ids, wire)

    def experiences(self, count, seed):
        labels = self.env.cpu().numpy().flatten()
        rng = np.random.default_rng(seed)
        groups = {}
        for index in rng.permutation(len(labels)):
            groups.setdefault(int(labels[index]), []).append(index)
        lookup = np.zeros((len(labels), count), dtype=np.int64)
        keep = np.zeros_like(lookup, dtype=bool)
        family_size = self.env.shape[1]
        for index, env in enumerate(labels):
            collection = [j for j in groups[int(env)] if j // family_size != index // family_size][:count-1]
            source = [index, *collection]
            lookup[index, :len(source)] = source
            keep[index, :len(source)] = True
        return (torch.as_tensor(lookup, device=self.device), torch.as_tensor(keep, device=self.device),
                float(keep.sum(-1).mean()))


class TeacherCache:
    def __init__(self, data, path, device, args, manifest):
        self.manifest = manifest
        self.tokens = torch.as_tensor(np.stack([tokens(v) for v in manifest["texts"]]), device=device).long()
        self.train_text_ids = torch.as_tensor(manifest["train_ids"], device=device)
        self.data = None
        self.facts = None
        self.token_targets = None
        if getattr(args, "token_cache", None):
            with np.load(args.token_cache, allow_pickle=False) as aligned:
                self.token_text = torch.as_tensor(aligned["inputs"], device=device).long()
                self.token_targets = torch.as_tensor(aligned["targets"], device=device)
                self.token_mask = torch.as_tensor(aligned["mask"], device=device)
        if path is None or not (path / "teacher.npz").exists():
            if args.model in DISTILL or args.model == "K" or args.strategy in {"reason", "unrelated", "pre", "frozen", "curriculum"}:
                raise ValueError("This run requires the teacher cache")
            return
        with np.load(path / "teacher.npz", allow_pickle=False) as cached:
            mode = "random" if args.model == "L" else args.target
            self.data = torch.as_tensor(cached[mode], device=device)
            records = json.loads((path / "linguistic_examples.json").read_text())
            keep = [i for i, r in enumerate(records) if
                    ((args.strategy == "unrelated" and r["topic"] == "unrelated") or
                     (args.strategy != "unrelated" and r["topic"] == "known") or
                     (args.strategy not in {"strict", "unrelated"} and r["topic"] == "quadratic")) and
                    (args.strategy == "reason" or r["accepted"])]
            self.facts = torch.as_tensor(cached["fact_tokens"][keep], device=device).long()
            self.questions = torch.as_tensor(cached["question_tokens"][keep], device=device).long()
            self.responses = torch.as_tensor([records[i]["expected"] for i in keep], device=device, dtype=torch.long)
            self.fact_features = torch.as_tensor(cached["language_" + ("middle" if mode == "middle" else "final")][keep], device=device)
            self.exposures = {label: sum(records[i]["topic"] == label for i in keep)
                              for label in ("known", "quadratic", "unrelated")}


def forward(args, model, batch, **kwargs):
    f, a, words, n, teacher, _, _, _, _, wiring = batch
    if args.model == "C":
        pred, aux, _ = model(f[:, None], a[:, None], wiring)
        return pred, None, aux, None
    return model(f, a, words, n, teacher, **kwargs)


def contrastive(language, visual, groups, future, family_size):
    a = nn.functional.normalize(language.float(), dim=-1)
    b = nn.functional.normalize(visual.float(), dim=-1)
    sim = (a @ b.T) / .12
    positive = groups[:, None] == groups[None, :]
    same_family = torch.arange(len(a), device=a.device) // family_size
    paired = same_family[:, None] == same_family[None, :]
    final = future.reshape(len(a), -1, 2)[..., 1]
    distinguishable = (final[:, None] - final[None, :]).abs().amax(-1) > .035
    mask = (~paired) | distinguishable | positive
    hard = paired & ~positive & mask
    scores = sim + hard * math.log(2)
    rows = torch.logsumexp(scores.masked_fill(~mask, -1e4), 1) - torch.logsumexp(sim.masked_fill(~positive, -1e4), 1)
    cols = torch.logsumexp(scores.masked_fill(~mask, -1e4), 0) - torch.logsumexp(sim.masked_fill(~positive, -1e4), 0)
    return .5 * (rows.mean() + cols.mean())


def hidden_loss(student, target, mode):
    s = student.float()
    t = target.float()
    if mode == "relational":
        sp, tp = [nn.functional.normalize(z - z.mean(0), dim=-1) for z in (s, t)]
        return nn.functional.mse_loss(sp @ sp.T, tp @ tp.T)
    return nn.functional.mse_loss(s, t)


def language_loss(args, model, cache, rng, include_main=True):
    select = torch.randint(len(cache.train_text_ids), (24,), generator=rng, device=cache.tokens.device)
    word_ids = cache.train_text_ids[select]
    words = cache.tokens[word_ids]
    if args.strategy == "mlm":
        mask = (torch.rand(words.shape, device=words.device, generator=rng) < .18) & (words > 1)
        if not mask.any():
            return words.new_zeros((), dtype=torch.float32), None
        states = model.text(words.masked_fill(mask, 1)).words
        return nn.functional.cross_entropy(model.masked_word(states[mask]).float(), words[mask]), None
    distill = args.model in DISTILL and args.strategy != "reason"
    total = None
    if distill and include_main:
        target = cache.data[word_ids]
        total = hidden_loss(model.teacher_projection(model.text(words).pooled), target, args.distill_loss)
    reason = None
    if len(cache.facts) and args.model != "L" and args.use_facts:
        ix = torch.randint(len(cache.facts), (8,), generator=rng, device=cache.tokens.device)
        features = model.text(cache.facts[ix]).pooled
        if distill:
            extra = hidden_loss(model.teacher_projection(features), cache.fact_features[ix], args.distill_loss)
            total = extra if total is None else .5 * (total + extra)
        answers = model.reason(model.text(cache.questions[ix]).pooled)
        reason = nn.functional.cross_entropy(answers.float(), cache.responses[ix])
    return total, reason


def scale_predictions(mean, std, stats):
    unscaled = mean.float() * stats[1] + stats[0]
    return unscaled.cpu().numpy(), None if std is None else (std * stats[1]).cpu().numpy()


@torch.inference_mode()
def predict(args, model, data, cache, stats, style=0, intervention=None, representation=False):
    output, stds, pool, film, auxiliaries = [], [], [], [], []
    for batch_rows in torch.arange(len(data.images), device=data.device).split(args.batch):
        batch = data.batch(batch_rows, style, cache.tokens, cache.data if args.model == "K" else None, args.model)
        f, a, words, n, teacher, state, future, env, ids, wire = batch
        options = {}
        if args.model != "C":
            if intervention == "no_interface":
                options["no_interface"] = True
            elif intervention == "shuffle":
                donor = data.text_id[(batch_rows + 17) % len(data.images), :, style]
                words = cache.tokens[donor]
                if args.model == "K":
                    teacher = cache.data[donor]
            elif intervention == "remove_tokens":
                words = words.clone()
                words[..., 2::3] = 0
            elif intervention is not None and intervention.startswith("head"):
                options["head"] = int(intervention[4:])
        moved_batch = f, a, words, n, teacher, state, future, env, ids, wire
        mean, spread, auxiliary, blueprint = forward(args, model, moved_batch, **options)
        mean, spread = scale_predictions(mean, spread, stats)
        output.append(mean)
        if spread is not None:
            stds.append(spread)
        if representation and blueprint is not None:
            pool.append(blueprint.pooled.float().cpu().numpy())
            auxiliaries.append(auxiliary.float().cpu().numpy())
            if args.model in ALIGN and data.video.numel():
                future_frames = data.video[batch_rows].flatten(0, 1).float() / 255
                future_actions = a.repeat_interleave(words.shape[1], dim=0)
                visual_vec = model.trajectory(future_frames, future_actions)
                film.append((model.language_alignment(blueprint.pooled).float().cpu().numpy(),
                             visual_vec.float().cpu().numpy()))
    return (np.concatenate(output), np.concatenate(stds) if stds else None,
            np.concatenate(pool) if pool else None, film, auxiliaries)


def calibration(mean, std, truth):
    diff = mean - truth
    z = diff / np.maximum(std, .0001)
    nll = .5 * z**2 + np.log(std) + .5 * np.log(2 * np.pi)
    coverage = {str(level): (abs(z) <= radius).mean(axis=(0, 1, 2, 3)).tolist()
                for level, radius in [(50, .67449), (80, 1.28155), (90, 1.64485), (95, 1.95996)]}
    return {"nll_position_velocity": nll.mean((0, 1, 2, 3)).tolist(),
            "coverage_position_velocity": coverage,
            "mean_std_position_velocity": std.mean((0, 1, 2, 3)).tolist()}


def retrieval(film, raw):
    language, scene = [np.concatenate(x) for x in zip(*film)]
    def norm(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
    similar = norm(language) @ norm(scene).T
    env = raw["env"].ravel()
    positive = env[:, None] == env[None, :]
    size, members = raw["env"].shape
    z = raw["future"][:, :, 0, :, 1]
    true_separation = (np.abs(z[:, :, None] - z[:, None, :]).max(-1) > .07)
    local = similar.reshape(size, members, size, members)[np.arange(size), :, np.arange(size)]
    local_positive = (raw["env"][:, :, None] == raw["env"][:, None, :])
    eligible = (true_separation & ~local_positive).any(-1)
    def scores(sim, labels):
        rank = np.take_along_axis(labels, np.argsort(-sim, axis=-1), axis=-1)
        k = rank.argmax(-1) + 1
        return {"top1": float((k == 1).mean()), "top5": float((k <= 5).mean()), "mrr": float((1/k).mean())}
    masked = np.where(true_separation | local_positive, local, -1e4)
    return {"text_to_video": scores(similar, positive), "video_to_text": scores(similar.T, positive),
            "paired_informative": scores(masked[eligible], local_positive[eligible]) if eligible.any() else None,
            "informative_pairs": int(eligible.sum())}


def representation_probe(train, test, train_y, test_y, fitting_env=None, test_env=None):
    x = train.astype(np.float64)
    scale = x.std(0).clip(.0001)
    train = (x - x.mean(0)) / scale
    test = (test - x.mean(0)) / scale
    mean = train_y.mean(0)
    w = np.linalg.solve(train.T @ train + 8 * np.eye(train.shape[1]), train.T @ (train_y - mean))
    error = (test @ w + mean) - test_y
    return {"property_rmse": np.sqrt(np.mean(error**2, axis=0)).tolist(),
            "mean_baseline_rmse": np.sqrt(np.mean((mean-test_y)**2, axis=0)).tolist()}


def gradient_profile(model, val, losses):
    params = [p for p in model.text.parameters() if p.requires_grad] if hasattr(model, "text") else []
    flat = {}
    for name, loss in losses.items():
        if loss is None or not loss.requires_grad or not params:
            continue
        g = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=True)
        flat[name] = torch.cat([(item.float().flatten() if item is not None else p.new_zeros(p.numel()))
                                for item, p in zip(g, params)]).detach()
    values = {name: float(value.norm()) for name, value in flat.items()}
    for name in ("distill", "alignment"):
        if "prediction" in flat and name in flat:
            cos = nn.functional.cosine_similarity(flat["prediction"], flat[name], dim=0)
            values["cosine_prediction_" + name] = float(cos)
    return values


def evaluate(args, model, cache, stats, test, store, label, initial_features, distilled_features):
    output, raw_probes, observed = {}, {}, {}
    validation_raw = test["validation"]
    val_data = Data(validation_raw, stats, cache.tokens.device)
    val_rep = predict(args, model, val_data, cache, stats, representation=True)[2]
    for split in SPLITS:
        item = test[split]
        data = Data(item, stats, cache.tokens.device)
        if args.model == "C" and split in NOVEL:
            continue
        results = {}
        reps = args.model in TEXT and split in {"id", "mu_outside", "composition"}
        mean, std, features, film, aux = predict(args, model, data, cache, stats, representation=reps)
        results["standard"] = measures(mean, item["future"], item["mask"])
        if std is not None:
            results["calibration"] = calibration(mean, std, item["future"])
        if split == "stiction":
            delta = lambda state: state[:, 3] - state[:, 2] - state[:, 1] + state[:, 0]
            d = delta(mean)[..., -1, 1] - delta(item["future"])[..., -1, 1]
            results["nonadditive_error_mps"] = float(np.sqrt(np.mean(d**2)))
        if reps and features is not None:
            observed[split] = features
            results["final_probe"] = representation_probe(val_rep, features,
                                                           validation_raw["numeric"].reshape(-1, item["numeric"].shape[-1]),
                                                           item["numeric"].reshape(-1, item["numeric"].shape[-1]))
        if film:
            results["retrieval"] = retrieval(film, item)
        if args.model in TEXT or args.model == "K":
            variants = range(1, len(VARIANTS)) if split in {"id", "mu_outside", "composition", "quadratic", "stiction"} else (3, 4)
            for v in variants:
                new, changed_std, *_ = predict(args, model, data, cache, stats, style=v)
                score = measures(new, item["future"], item["mask"])
                score["change_from_literal_rms_mps"] = float(np.sqrt(np.mean((new[..., -1, 1] - mean[..., -1, 1])**2)))
                if changed_std is not None:
                    score["mean_std"] = changed_std.mean(axis=(0, 1, 2, 3)).tolist()
                results[VARIANTS[v]] = score
            if args.diagnostics and split == "id":
                for mode in ("shuffle", "remove_tokens", "no_interface", "head0", "head1", "head2", "head3"):
                    new, *_ = predict(args, model, data, cache, stats, intervention=mode)
                    results[mode] = measures(new, item["future"], item["mask"])
                    results[mode]["change_from_literal_rms_mps"] = float(np.sqrt(np.mean((new[..., -1, 1] - mean[..., -1, 1])**2)))
        if args.diagnostics and split == "id" and features is not None:
            store.arrays(f"{label}-geometry.npz", representations=features, initial=initial_features,
                         distilled=distilled_features, teacher=cache.data[item["text_id"][..., 0]].cpu().numpy() if cache.data is not None else features,
                         numerical=item["numeric"], prediction=mean, truth=item["future"])
        output[split] = results
    return output


@torch.inference_mode()
def text_features(model, raw, cache, batch):
    if not hasattr(model, "text"):
        return np.empty((0,))
    ids = torch.as_tensor(raw["text_id"][..., 0].flatten(), device=cache.tokens.device)
    return torch.cat([model.text(cache.tokens[index]).pooled.float().cpu() for index in ids.split(batch * 5)]).numpy()


def train(args):
    device = torch.device(args.device)
    gpu = device.type == "cuda"
    if gpu:
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(args.seed)
    rng = torch.Generator(device=device).manual_seed(args.seed)
    manifest = json.loads((args.data / "language.json").read_text())
    cache = TeacherCache(args.data, args.teacher, device, args, manifest)
    raw = merge(load(args.data / "train_friction.npz"), load(args.data / "train_composition.npz"))
    augmented = add_verified_paraphrases(raw, cache, args.paraphrases) if args.paraphrases else 0
    families = len(raw["images"])
    ids = np.random.default_rng(args.seed).permutation(families)[:math.ceil(families * args.fraction / 100)]
    raw = {k: v[ids] for k, v in raw.items()}
    stats = training_stats(raw, device)
    training = Data(raw, stats, device)
    tests = {name: load(args.data / f"{name}.npz") for name in ("validation", *SPLITS)}
    val = Data(tests["validation"], stats, device)
    model = (Dynamics("G", width=128) if args.model == "C" else
             Student(args.model, width=args.width, pooling=args.pooling, injection=args.injection,
                     probabilistic=args.probabilistic, strategy=args.strategy)).to(device)
    declared_parameters = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0016, fused=gpu)
    pre_logs, steps_log, grad_logs = [], [], []
    started = monotonic()
    model.eval()
    diagnostic_data = tests["id"]
    initial = text_features(model, diagnostic_data, cache, args.batch) if args.diagnostics else np.empty(0)
    pre_steps = args.pre_steps if args.strategy in {"pre", "frozen", "curriculum", "mlm"} else 0
    for step in range(pre_steps):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss, reason = language_loss(args, model, cache, rng)
        total = loss if reason is None else ((loss if loss is not None else 0) + .2 * reason)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
        optimizer.step()
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == pre_steps:
            pre_logs.append({"step": step + 1, "objective": float(total.detach())})
    model.eval()
    distilled = text_features(model, diagnostic_data, cache, args.batch) if args.diagnostics else np.empty(0)
    if args.strategy == "frozen":
        model.text.requires_grad_(False)
    extras = training.experiences(args.experiences, args.seed) if args.model in ALIGN else None
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.0016, fused=gpu)
    label = f"{args.model}-{args.strategy}-{args.seed}-w{args.width}-f{args.fraction}-s{args.steps}"
    label += f"-{args.tag}" if args.tag else ""
    output_path = args.out / (label + ".json")
    if output_path.exists():
        return
    store = Artifacts(args.out)
    weights = args.out / "weights" / f"{label}.pt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    best, best_step = float("inf"), 0
    running = torch.zeros(7, device=device)
    accumulation = 0
    n = len(ids)
    steps = args.steps if not args.passes else args.passes * math.ceil(n / args.batch)
    rank = None
    viz_seconds = monotonic() - started
    train_seconds_start = monotonic()
    for step in range(1, steps + 1):
        model.train()
        if args.passes:
            if rank is None or len(rank) == 0:
                rank = torch.randperm(n, generator=rng, device=device)
            rows, rank = rank[:args.batch], rank[args.batch:]
        else:
            rows = torch.randint(n, (args.batch,), generator=rng, device=device)
        style = int(torch.randint(3, (), generator=rng, device=device))
        batch = training.batch(rows, style, cache.tokens,
                               cache.data if args.model in DISTILL or args.model == "K" else None, args.model)
        f, a, words, numeric, target, present, future, env, text_ids, _ = batch
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16) if gpu else nullcontext():
            prediction, sigma, aux, embedded = forward(args, model, batch)
            cf_on = args.model != "A" and not args.no_cf and (args.strategy != "curriculum" or step > steps*.30)
            loss, terms = prediction_loss(prediction, aux, present, future, training.mask[rows], float(cf_on))
            if sigma is not None:
                prob = .5 * (((future - prediction.float()) / sigma)**2) + sigma.log()
                loss = loss + .1 * prob.mean()
            distillation, alignment, reasoning, inv = None, None, None, None
            teach = args.strategy in {"joint", "curriculum", "strict", "unrelated"}
            if args.model in DISTILL and teach and args.strategy != "unrelated":
                if cache.token_targets is None:
                    distillation = hidden_loss(model.teacher_projection(embedded.pooled), target.flatten(0, 1), args.distill_loss)
                else:
                    subset = torch.randint(len(cache.token_text), (24,), generator=rng, device=device)
                    mask = cache.token_mask[subset]
                    guess = model.teacher_projection(model.text(cache.token_text[subset]).words).float()
                    error = (guess-cache.token_targets[subset].float()).square()
                    distillation = (error * mask.unsqueeze(-1)).sum() / (128 * mask.sum().clamp_min(1))
            if args.model in TEXT and args.use_facts and args.strategy in {"joint", "curriculum", "strict", "unrelated", "reason"} and args.model != "L":
                fact_loss, reasoning = language_loss(args, model, cache, rng, include_main=False)
                if fact_loss is not None:
                    distillation = fact_loss if distillation is None else .5 * (distillation + fact_loss)
            if args.model in ALIGN:
                lookup, keeps, effective = extras
                ix = (rows[:, None] * env.shape[1] + torch.arange(env.shape[1], device=device)).flatten()
                selected = lookup[ix]
                fvid = training.video.flatten(0, 1)[selected].flatten(0, 1).float() / 255
                facts = training.actions[selected.flatten() // env.shape[1]]
                reprs = model.trajectory(fvid, facts).reshape(len(ix), args.experiences, -1)
                mask = keeps[ix].unsqueeze(-1)
                vis = (reprs * mask).sum(1) / mask.sum(1).clamp_min(1)
                alignment = contrastive(model.language_alignment(embedded.pooled), vis, env.flatten(), future,
                                        env.shape[1])
            if args.invariance and args.model in TEXT:
                alternative = training.batch(rows, (style + 1) % 3, cache.tokens, None, args.model)
                changed, *_ = forward(args, model, alternative)
                inv = (prediction.float() - changed.float()).square().mean()
        base = loss
        if args.strategy == "curriculum" and step < steps*.12:
            loss = .15 * base
        if distillation is not None:
            loss = loss + args.distill_weight * distillation
        if alignment is not None:
            loss = loss + args.align_weight * alignment
        if reasoning is not None:
            loss = loss + .08 * reasoning
        if inv is not None:
            loss = loss + .15 * inv
        if args.diagnostics and step in {1, min(200, steps), steps}:
            record = gradient_profile(model, base, {"prediction": base, "distill": distillation,
                                                     "alignment": alignment, "reasoning": reasoning})
            grad_logs.append({"step": step, **record})
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
        optimizer.step()
        records = [loss.detach(), *terms.detach(), *(x.detach() if x is not None else loss.new_zeros(())
                                                     for x in (distillation, alignment, reasoning))]
        running += torch.stack(records).float()
        accumulation += 1
        if step == 1 or step == steps or step % min(200, max(1, steps//5)) == 0:
            model.eval()
            pred, _, *_ = predict(args, model, val, cache, stats)
            norm = stats[1].cpu().numpy()
            score = float(np.mean(((pred-tests["validation"]["future"]) / norm)**2))
            m = measures(pred, tests["validation"]["future"], tests["validation"]["mask"])
            record = {"step": step, "validation_loss": score, "val_velocity_rmse": m["velocity_rmse_mps"],
                      "val_cf_rmse": m["cf_velocity_rmse_mps"], "train_losses": (running / accumulation).tolist(),
                      "seconds": monotonic() - started}
            print(label, record, flush=True)
            steps_log.append(record)
            running.zero_()
            accumulation = 0
            if score < best:
                best, best_step = score, step
                torch.save({"model": model.state_dict(), "settings": vars(args) | {"data": None, "out": None, "teacher": None, "token_cache": None, "paraphrases": None},
                            "stats": [x.tolist() for x in stats], "step": step}, weights)
    if not best_step:
        raise RuntimeError("No finite validation checkpoint")
    model.load_state_dict(torch.load(weights, weights_only=True, map_location=device)["model"])
    model.eval()
    duration = monotonic() - train_seconds_start
    benchmark = evaluate(args, model, cache, stats, tests, store, label, initial, distilled)
    test = Data(tests["id"], stats, device)
    evaluation_batch = test.batch(torch.arange(min(len(test.images), args.batch), device=device),
                                  0, cache.tokens, cache.data if args.model == "K" else None, args.model)
    if gpu:
        torch.cuda.synchronize()
    tick = monotonic()
    with torch.inference_mode():
        for _ in range(10):
            forward(args, model, evaluation_batch)
    if gpu:
        torch.cuda.synchronize()
    store.json(output_path.name, {
        "model": args.model, "seed": args.seed, "strategy": args.strategy, "width": args.width,
        "tag": args.tag, "device": torch.cuda.get_device_name() if gpu else str(device),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_student_parameters": declared_parameters,
        "deployment_parameters": declared_parameters if args.model == "C" else model.deployment_parameters(),
        "teacher_at_inference": args.model == "K", "teacher_parameters": 3085938688 if args.model == "K" else 0,
        "batch_families": args.batch, "sensory_families": n, "verified_training_paraphrases": augmented, "sensory_trajectories": n * raw["future"].shape[1],
        "training_family_ids": raw["families"].tolist(), "steps": steps, "passes": args.passes, "best_step": best_step,
        "language_exposure": cache.exposures if cache.facts is not None and args.use_facts else {},
        "language_target_descriptions_available": len(cache.train_text_ids) if args.model in DISTILL else 0,
        "distillation_target": args.target, "distillation_loss": args.distill_loss, "distill_weight": args.distill_weight,
        "trajectory_experience_limit": args.experiences, "average_distinct_experiences": extras[-1] if extras else None,
        "alignment_weight": args.align_weight, "probabilistic": args.probabilistic,
        "seconds_training": duration, "seconds_pretraining_and_setup": viz_seconds,
        "student_inference_ms_per_trajectory": 100*(monotonic()-tick) / evaluation_batch[2].shape[:2].numel(),
        "peak_cuda_bytes": torch.cuda.max_memory_allocated() if gpu else None,
        "pretraining": pre_logs, "curves": steps_log, "gradient_profiles": grad_logs,
        "checkpoint": str(weights), "results": benchmark,
    })


def arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", choices=MODES, required=True)
    cli.add_argument("--strategy", choices=STRATEGIES, default="scratch")
    cli.add_argument("--seed", type=int, default=17)
    cli.add_argument("--width", type=int, default=96)
    cli.add_argument("--steps", type=int, default=1100)
    cli.add_argument("--pre-steps", type=int, default=320)
    cli.add_argument("--passes", type=int, default=0)
    cli.add_argument("--fraction", type=int, choices=(1, 5, 10, 25, 50, 100), default=100)
    cli.add_argument("--batch", type=int, default=12)
    cli.add_argument("--experiences", type=int, choices=(1, 2, 4, 8), default=1)
    cli.add_argument("--distill-weight", type=float, default=.15)
    cli.add_argument("--align-weight", type=float, default=.08)
    cli.add_argument("--target", choices=("middle", "final"), default="final")
    cli.add_argument("--distill-loss", choices=("hidden", "relational"), default="hidden")
    cli.add_argument("--injection", choices=("initial", "every"), default="every")
    cli.add_argument("--pooling", choices=("mean", "learned"), default="mean")
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--teacher", type=Path)
    cli.add_argument("--token-cache", type=Path)
    cli.add_argument("--paraphrases", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--tag", default="")
    cli.add_argument("--use-facts", action="store_true")
    cli.add_argument("--invariance", action="store_true")
    cli.add_argument("--probabilistic", action="store_true")
    cli.add_argument("--no-cf", action="store_true")
    cli.add_argument("--diagnostics", action="store_true")
    return cli.parse_args()


if __name__ == "__main__":
    train(arguments())
