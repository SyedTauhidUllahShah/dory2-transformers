"""Dory 2.0 models and opt-in registration with Transformers."""

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from .configuration_dory2 import Dory2Config
from .modeling_dory2 import Dory2ForCausalLM, Dory2Model, Dory2PreTrainedModel

__all__ = ["Dory2Config", "Dory2ForCausalLM", "Dory2Model", "Dory2PreTrainedModel", "register"]


def register() -> None:
    """Register the model in this process without replacing another Dory2 implementation."""
    key = Dory2Config.model_type
    if key in CONFIG_MAPPING:
        if CONFIG_MAPPING[key] is not Dory2Config:
            raise ValueError(f"Another configuration is already registered for {key!r}")
        return
    AutoConfig.register(key, Dory2Config)
    AutoModel.register(Dory2Config, Dory2Model)
    AutoModelForCausalLM.register(Dory2Config, Dory2ForCausalLM)
