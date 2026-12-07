# V8 formal blueprint language

A program has a V6 behavior section, a line containing `PROCEDURE`, and a V8 procedure. Behavior retains typed `DEFINE`, mandatory `REQUIRE` rules, preferences, safety and temporal conditions, and per-axis `FIX` and `DELEGATE`. The behavioral compiler provides signed margins, requirement priorities, dependencies, validity and state Jacobians. The published procedure uses those values at runtime. [Verified generic procedure](programs/verified.procedure)

| Construct | Meaning |
| --- | --- |
| `LET table = LOCAL_CORRECTIONS()` | Bind the current correction table. Its values are recomputed from the active observations. |
| `LET body = SELECT(table)` | Select an eligible movable object and bind its ID until this instruction executes again. |
| `IF predicate` / `ELSE` / `END` | Conditional branch over the current interpreter context. |
| `WHILE predicate LIMIT n` / `END` | Repeat a block, at most 24 entries per loop activation. |
| `SEQ` / `END` | Execute child instructions in order. |
| `APPROACH(body, DIRECTION)` / `CONTACT(body, DIRECTION)` | Specify the body and goal-relative direction. |
| `PUSH(body, DISPLACEMENT)` | Specify the body and a bounded target displacement. |
| `REPOSITION(body, DIRECTION)` | Request a fresh approach relative to the desired direction. |
| `WAIT(predicate)` / `STOP` | Wait for an observable condition or terminate the procedure. |

Every physical instruction and `WAIT` declares `TIMEOUT n`, where `1 ≤ n ≤ 40`. Physical arguments accept a bound movable object or the literal object A, B or C. Predicates include `ACTIVE`, `SATISFIED`, `HAS_TARGET`, `FAILED`, `ALIGNED`, `TOUCHING`, and `TRUE`. The compiler checks binding scope, argument types, loop and timeout ranges, and bytecode size. The runtime bounds instantaneous dispatch work at each control sample. It never evaluates arbitrary Python or makes a simulator call.

For valid and unmet terminal or unlatched eventual requirements, each candidate object receives a damped signed least-squares step. The numerator is the sum of negative positional Jacobians weighted by their individual violations. The denominator is the sum of active squared positional Jacobians plus `0.12`. Each correction is capped at 0.24 metres. Candidates are ranked by descent strength divided by `0.23 + pusher distance`. The one-free-axis case tests observed lateral reach and projects the correction into that axis. Mandatory requirements retain their original priorities, monitors and scores. The correction estimates local progress, and reevaluation after pushing handles nonlinearity without simulator lookahead.

Generated programs undergo independent preflight validation against the task. The validator checks safety policy and fixed-axis preservation, matches objective margins and rule types on feasible and perturbed observation probes, and requires at least one reachable physical instruction on an unsatisfied probe. This is a finite test over observations, alongside deterministic grammar validation. [Program verifier results](program_verification.json)
