"""Training, evaluation and benchmark tooling for the Cobb angle service.

Not part of the served package (``spinecobb``) and never copied into the Docker
image. Needs PyTorch (see training/requirements.txt). Scripts in training/ put
the repository root and training/ on ``sys.path`` (``cobbtrain.paths``).
"""
