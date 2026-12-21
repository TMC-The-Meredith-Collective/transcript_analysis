"""Model-backed providers. Each loads a pinned model from the local model
directory (see nlp_ta.models) and raises ProviderUnavailable, with the command
that fixes it, when the model extra or the model files are missing."""
