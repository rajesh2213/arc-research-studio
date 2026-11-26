from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

Backend = Literal["local", "api"]


@dataclass
class ResearchModel:
    model_name: str
    backend: Backend
    adapter: str | None = None
    load_in_4bit: bool = False
    tokenizer: Any = None
    model: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def generate(
        self,
        prompt: str | None = None,
        *,
        messages: Sequence[dict[str, str]] | None = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        if self.backend == "api":
            return self._generate_api(
                prompt=prompt,
                messages=messages,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                **kwargs,
            )
        return self._generate_local(
            prompt=prompt,
            messages=messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            **kwargs,
        )

    def _generate_local(
        self,
        prompt: str | None,
        messages: Sequence[dict[str, str]] | None,
        max_new_tokens: int,
        temperature: float,
        **kwargs: Any,
    ) -> str:
        import torch

        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Local model is not loaded.")

        if messages is not None:
            text = self.tokenizer.apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=True,
            )
        elif prompt is not None:
            text = prompt
        else:
            raise ValueError("Provide prompt= or messages=.")

        inputs = self.tokenizer(text, return_tensors="pt")
        device = getattr(self.model, "device", None)
        if device is None:
            try:
                device = next(self.model.parameters()).device
            except StopIteration:
                device = torch.device("cpu")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.eos_token_id,
            **kwargs,
        }
        if temperature and temperature > 0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
        else:
            gen_kwargs["do_sample"] = False

        with torch.no_grad():
            out = self.model.generate(**inputs, **gen_kwargs)
        gen_ids = out[0][inputs["input_ids"].shape[-1] :]
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True)

    def _generate_api(
        self,
        prompt: str | None,
        messages: Sequence[dict[str, str]] | None,
        max_new_tokens: int,
        temperature: float,
        **kwargs: Any,
    ) -> str:
        from openai import OpenAI

        from credentials.openai_key import OpenAIKeyUnavailable, resolve_openai_api_key

        try:
            api_key = resolve_openai_api_key()
        except OpenAIKeyUnavailable as exc:
            raise RuntimeError(str(exc)) from exc

        if messages is not None:
            chat_messages = [dict(m) for m in messages]
        elif prompt is not None:
            chat_messages = [{"role": "user", "content": prompt}]
        else:
            raise ValueError("Provide prompt= or messages=.")

        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=self.model_name,
            messages=chat_messages,
            temperature=temperature,
            max_tokens=max_new_tokens,
        )
        content = response.choices[0].message.content
        if not content:
            raise RuntimeError("API backend returned an empty response.")
        return content


def load_research_model(
    model_name: str,
    adapter: str | Path | None = None,
    *,
    backend: Backend = "local",
    load_in_4bit: bool = False,
    device_map: str | None = "auto",
    torch_dtype: Any = None,
) -> ResearchModel:
    if backend == "api":
        return ResearchModel(
            model_name=model_name,
            backend="api",
            adapter=str(adapter) if adapter else None,
            load_in_4bit=load_in_4bit,
            metadata={"note": "API backend stub"},
        )

    return _load_local_causal_lm(
        model_name=model_name,
        adapter=adapter,
        load_in_4bit=load_in_4bit,
        device_map=device_map,
        torch_dtype=torch_dtype,
    )


def _load_local_causal_lm(
    model_name: str,
    adapter: str | Path | None,
    load_in_4bit: bool,
    device_map: str | None,
    torch_dtype: Any,
) -> ResearchModel:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .quantization import create_bitsandbytes_config, require_cuda_for_qlora

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch_dtype
    if dtype is None:
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        elif torch.cuda.is_available():
            dtype = torch.float16
        else:
            dtype = torch.float32

    load_kwargs: dict[str, Any] = {}
    if device_map is not None and torch.cuda.is_available():
        load_kwargs["device_map"] = device_map

    if load_in_4bit:
        require_cuda_for_qlora()
        bnb = create_bitsandbytes_config()
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb,
            dtype=bnb.bnb_4bit_compute_dtype,
            **load_kwargs,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
            **load_kwargs,
        )
        if "device_map" not in load_kwargs:
            model = model.to("cuda" if torch.cuda.is_available() else "cpu")

    adapter_path = str(adapter) if adapter is not None else None
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)

    mode = "qlora" if load_in_4bit else ("lora" if adapter_path else "base")
    return ResearchModel(
        model_name=model_name,
        backend="local",
        adapter=adapter_path,
        load_in_4bit=load_in_4bit,
        tokenizer=tokenizer,
        model=model,
        metadata={"mode": mode},
    )
