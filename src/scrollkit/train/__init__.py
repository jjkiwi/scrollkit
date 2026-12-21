"""Fine-tuning the published PHerc0172 TimeSformer on scrollkit labels (runs in Colab).

Submodules that need torch (`model`, `loop`, `predict`, `run`) import it themselves; importing this
package or the numpy-only parts (`snapshot`, `patches`, `uncertain`, `heldout`) works without torch.
"""
