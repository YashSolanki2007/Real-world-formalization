# Executable delivery language

The grammar uses balanced parenthesized expressions and a fixed case-sensitive vocabulary. A program has one ALWAYS clause, one UNTIL clause, and a body. The termination clause conjoins exact task requirements expressed as “collected at least n,” with overshoot or an out-of-order delivery caught by the actual delivery audit.

    (PROGRAM (ALWAYS NO_COLLISION NO_DAMAGE NO_RESTRICTED)
      (UNTIL (COLLECTED RED BIN_A 2))
      (REPEAT 2
        (SEQ (LET x (SELECT RED NEAR)) (APPROACH x)
          (RETRY (ACQUIRE x) (CARRYING x))
          (TRANSPORT x BIN_A) (RELEASE x BIN_A))))

- SELECT binds a typed object marker. FIRST and LAST use marker order. NEAR uses Manhattan separation over observable positions and breaks ties by marker. It neither checks reachability nor generates directions.
- APPROACH completes when the agent reaches the bound physical object. ACQUIRE completes when the bound marker is visibly held. TRANSPORT completes while holding it at the designated bin. RELEASE completes when that same marker is observed deposited at the specified bin.
- REPEAT takes a fixed integer from 1 to 8. SEQ evaluates its children in order. IF accepts a CARRYING predicate, and each branch has bounded code. RETRY takes acquisition and the matching carrying predicate. Its active instruction persists after failed acquisition. WAIT TRUE expresses a no-op rather than a new physical skill.
- ALWAYS accepts collision, restricted-entry, damage, fragile-acquisition, and color-pickup prohibitions. UNTIL lists public deposited counts by color and destination.
- Programs compile to at most 128 instructions, with a 160-tick interpreter guard and an evaluation cap of 108 physical actions. The compiler checks token syntax, bound object variables, destination types, contradictory color requirements, contact and custody prerequisites, and agreement of the abstract delivery schedule with termination counts.

The interpreter retains program counter, bindings, number of deliveries remaining, operation completion count, retry/recovery metadata, and finish/failure flags. A lost target, incorrect cargo, or disturbed approach can request another neural physical operation without choosing any primitive action. The verifier checks consistency along the abstract empty-hand initialization path. It does not certify stochastic feasibility or arbitrary external machine state. Candidate layouts pass a separate observable inventory check and privileged data-generation connectivity filter. Unsupported physical commands and ill-typed programs are excluded and logged separately. Their rejection is not a physical-execution result.
