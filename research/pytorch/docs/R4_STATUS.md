# R4 bounded architectural decoupling

Use `SubstrateSpec` and `fit_substrate` from `architectures.hybrid.budget` for whole-model parameter caps. Count every registered parameter once (including frozen parameters), not activations, optimizer state or transient expert leaves. Dense width or expert count is rounded down to an integer; unused budget is reported. Old `mode/target` interface is retained strictly for R3 reproduction; its target is not a cap.

`AddressGeometry` independently specifies page anchors, token width, key width and MLP dimensions. Defaults reproduce R3. APRA's 16-dimensional address interface and byte vocabulary 259 remain fixed. `TokenEmbedding` and parameter-free `TiedReadout` are independently reusable. No PLE integration, alternate topology, full context or large model execution is qualified.
