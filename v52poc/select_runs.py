"""Apply published pilot thresholds to frozen scores."""
import json
from pathlib import Path

from .data import RESULT
from .report import avg,case,read

def main():
    out=RESULT
    protocol=read(out/"configs"/"protocol.json")
    expert=read(out/"evaluation"/"pilot-expert.json")
    qualified={case(r) for r in expert["rows"] if r["success"]}
    keys=("familiar","v5_topology","novel_static","novel_mid_episode","axis_swap")
    scores={}
    for model in "ABCDE":
        r=read(out/"evaluation"/f"pilot-{model}-s1741-w96.json")["rows"]
        scores[model]={k:avg([x for x in r if x["suite"]==k and case(x) in qualified],"success") for k in keys}
    families=("v5_topology","novel_static")
    replicate=any(scores[model][k]-scores["B"][k]>=.05 for model in "DE" for k in families)
    permitted=[a for a in "DE" if scores[a]["familiar"]>=.70 and scores[a]["novel_static"]>=.50]
    picked=max(permitted,key=lambda a:sum(scores[a][k] for k in (*families,"novel_mid_episode"))) if permitted else None
    data={"protocol":protocol,"seed":1741,"confirmed_cases":len(qualified),"pilot_success":scores,
          "replicate":replicate,"replication_architectures":"ABCDE" if replicate else "",
          "interleaved":picked is not None,"interleaved_base":picked,
          "interleaved_reason":"At least one populated model crossed the preregistered competence gate."
             if picked else "Neither D nor E reached both 70% familiar and 50% new-expression success in the pilot."}
    draft=out/"selection.json.part"
    draft.write_text(json.dumps(data,indent=2)+"\n")
    draft.replace(out/"selection.json")
    print(json.dumps(data),flush=True)

if __name__=="__main__": main()
