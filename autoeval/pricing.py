"""Pricing module for calculating LLM costs."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import yaml


@dataclass
class ModelPricing:
    """Pricing information for a model."""

    input_price: float  # per 1M tokens
    output_price: float  # per 1M tokens

    def calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate cost in USD for given token counts."""
        input_cost = (input_tokens / 1_000_000) * self.input_price
        output_cost = (output_tokens / 1_000_000) * self.output_price
        return round(input_cost + output_cost, 6)


class PricingManager:
    """Manages pricing data for all models."""

    def __init__(self, pricing_file: Optional[Path] = None):
        self._pricing: Dict[str, ModelPricing] = {}
        self._pricing_file = pricing_file or Path(__file__).parent.parent / "data" / "pricing.yaml"
        self._load_pricing()

    def _load_pricing(self) -> None:
        """Load pricing from YAML file."""
        if not self._pricing_file.exists():
            # Use default pricing
            self._pricing = self._get_default_pricing()
            return

        try:
            with open(self._pricing_file) as f:
                data = yaml.safe_load(f)

            for provider, models in data.get("providers", {}).items():
                for model_id, prices in models.items():
                    mp = ModelPricing(
                        input_price=prices.get("input", 0.0),
                        output_price=prices.get("output", 0.0),
                    )
                    # Store under both the provider-prefixed key and the bare id so
                    # the lookup works whether the caller passes "gpt-5" or "openai/gpt-5".
                    self._pricing[model_id] = mp
                    if provider != "default":
                        self._pricing[f"{provider}/{model_id}"] = mp
        except Exception:
            self._pricing = self._get_default_pricing()

    def _get_default_pricing(self) -> Dict[str, ModelPricing]:
        """Get default pricing data."""
        return {
            # Anthropic
            "claude-opus-4-7": ModelPricing(15.0, 75.0),
            "claude-sonnet-4-6": ModelPricing(3.0, 15.0),
            "claude-haiku-4-5": ModelPricing(0.25, 1.25),
            # OpenAI
            "gpt-5": ModelPricing(1.25, 10.0),
            "gpt-5-mini": ModelPricing(0.25, 2.0),
            # Google
            "gemini-2.5-pro": ModelPricing(1.25, 10.0),
            "gemini-2.5-flash": ModelPricing(0.30, 2.50),
            # OpenRouter
            "deepseek/deepseek-chat-v3": ModelPricing(0.27, 1.10),
            "meta-llama/llama-3.1-405b": ModelPricing(2.0, 8.0),
            "mistralai/mistral-large": ModelPricing(2.0, 6.0),
        }

    def get_pricing(self, model_id: str) -> Optional[ModelPricing]:
        """Get pricing for a model. Tries exact id, then short id without provider prefix."""
        if model_id in self._pricing:
            return self._pricing[model_id]
        if "/" in model_id:
            short_id = model_id.split("/", 1)[-1]
            if short_id in self._pricing:
                return self._pricing[short_id]
        return None

    _warned: set = set()

    def calculate_cost(
        self,
        model_id: str,
        input_tokens: int,
        output_tokens: int,
    ) -> float:
        """Cost in USD. Returns 0.0 for unpriced models and warns once per model."""
        pricing = self.get_pricing(model_id)
        if pricing:
            return pricing.calculate_cost(input_tokens, output_tokens)
        if model_id and model_id not in self._warned:
            self._warned.add(model_id)
            import logging
            logging.getLogger("autoeval.pricing").warning(
                "No pricing entry for model %r — cost will be reported as $0. "
                "Add it to data/pricing.yaml to fix.", model_id
            )
        return 0.0

    def list_models(self) -> Dict[str, ModelPricing]:
        """List all models with pricing."""
        return self._pricing.copy()


# Global pricing manager instance
pricing_manager = PricingManager()


def calculate_cost(model_id: str, input_tokens: int, output_tokens: int) -> float:
    """Calculate cost for a model and token counts."""
    return pricing_manager.calculate_cost(model_id, input_tokens, output_tokens)


def get_model_pricing(model_id: str) -> Optional[ModelPricing]:
    """Get pricing information for a model."""
    return pricing_manager.get_pricing(model_id)
