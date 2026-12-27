# After-change qualification (tested commit 51faed6)

Run with an environment installed from the tested tree (same package list as the baseline environment). A first
attempt used the baseline environment, whose editable install resolves the packages to the pre-change tree; its
dependency check failed for that reason and the run was discarded.

Result: 1052/1054 checks, 36 blocked gates, failed suite `q6_experts` only. Failures and blocked gates are identical
to the baseline (`../QUALIFICATION_COMPARE.json`), including the two expert gains (0.0286, 0.0441); the added suite
`q17_relational_control` passes 42/42. Host kernel and CPU clock differ from the baseline run (`host.txt`).
