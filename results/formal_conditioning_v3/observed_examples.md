# Observed V3 example
The saved training record and inference log below come from simulator execution.
## Annotated demonstration
    (PROGRAM (ALWAYS NO_COLLISION NO_DAMAGE) (UNTIL (COLLECTED GREEN BIN_A 1)) (SEQ (SEQ (LET x (SELECT GREEN NEAR)) (APPROACH x) (RETRY (ACQUIRE x) (CARRYING x)) (TRANSPORT x BIN_A) (RELEASE x BIN_A))))
The recorded condition fields were [3, 45, 1, 45, 1, 7, 3, 5]. The expert action was 1 and the actual event code was 8.
## Successful execution trace
    (PROGRAM (ALWAYS NO_COLLISION NO_DAMAGE NO_RESTRICTED) (UNTIL (COLLECTED BLUE BIN_A 1) (COLLECTED GREEN BIN_B 1)) (SEQ (SEQ (LET x (SELECT BLUE FIRST)) (APPROACH x) (RETRY (ACQUIRE x) (CARRYING x)) (TRANSPORT x BIN_A) (RELEASE x BIN_A)) (SEQ (LET x (SELECT GREEN NEAR)) (APPROACH x) (RETRY (ACQUIRE x) (CARRYING x)) (TRANSPORT x BIN_B) (RELEASE x BIN_B))))
| Step | Program counter | Operation ID | Target tile | Chosen action | Neural probabilities in action order | Actual event |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | 1 | 13 | 3 | 0.361, 0.019, 0.049, 0.568, 0.001, 0.000, 0.002 | 16 |
| 6 | 2 | 2 | 13 | 4 | 0.000, 0.000, 0.000, 0.000, 1.000, 0.000, 0.000 | 38 |
| 7 | 3 | 3 | 3 | 2 | 0.440, 0.004, 0.548, 0.007, 0.000, 0.000, 0.000 | 12 |
| 10 | 4 | 4 | 3 | 5 | 0.000, 0.000, 0.000, 0.000, 0.000, 1.000, 0.000 | 44 |
| 11 | 6 | 1 | 42 | 2 | 0.000, 0.392, 0.451, 0.155, 0.001, 0.001, 0.001 | 12 |
| 19 | 7 | 2 | 42 | 4 | 0.000, 0.000, 0.000, 0.000, 1.000, 0.000, 0.000 | 37 |
| 20 | 8 | 3 | 20 | 0 | 0.576, 0.009, 0.036, 0.378, 0.000, 0.000, 0.001 | 4 |
| 25 | 9 | 4 | 20 | 5 | 0.000, 0.000, 0.000, 0.000, 0.000, 1.000, 0.000 | 43 |

The compressed files contain the full categorical input, public observations, conditions, and outputs.
The action order is up, down, left, right, pick, drop, stay. Tile IDs use row-major coordinates.
