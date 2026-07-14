# Direct-writer manifest and G0 conformance verdict

- Bound state B: last 64 of 384 residual dimensions.
- Declared commit operators W (1): backbone.bind
- Extracted post-re-stamp direct writers into B (20): backbone.core.0.attn, backbone.core.0.mlp, backbone.core.1.attn, backbone.core.1.mlp, backbone.core.2.attn, backbone.core.2.mlp ...
- Initializers populating B before the first re-stamp (0): 
- Undeclared direct writers (extracted \ W): 20

**G0 conformance: FAIL** (extracted writer set strictly contains W: the shared core writes B after each re-stamp)
