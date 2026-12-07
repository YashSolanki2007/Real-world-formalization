# Procedural formalization

The library parses typed `LET` predicates and ordered `PHASE` predicates. It supports field references, numeric comparisons and Boolean expressions. It does not execute arbitrary expressions or supply exact controls. Each evaluation concerns one requirement and one movable object.

| Phase | Evaluated condition | Guidance represented by the phase |
| --- | --- | --- |
| Preserve | Eligible requirement satisfied or eventual event latched, with positional support | Avoid unnecessary motion on settled work |
| Push | Suitable side, near contact, valid contact normal, and productive observed object velocity | Maintain productive contact |
| Reposition | Near contact with unsuitable approach or recent contact without productive motion | Regain a suitable approach |
| Establish | Suitable approach without an earlier applicable phase | Close the remaining contact gap |
| Approach | Active relevant requirement | Seek an appropriate side |

Earlier phases take precedence for the same requirement and object. Several requirements and objects can simultaneously carry different phases. The separate `suitable`, `ready`, `productive` and `recent_contact` flags supplement the phase indicators. A missing phase is represented by all-zero phase flags. Two observed near-contact frames in the same program phase are required for `recent_contact`. The first observation after any edit, including a numerical edit that retains its source text, resets that history condition. Equivalent logic operates on training replay indices and live rollout phase boundaries.

These are procedural inputs to the learned controller. Mandatory behavioral conditions, temporal success criteria, and fixed-axis command assignments remain those of V6.
