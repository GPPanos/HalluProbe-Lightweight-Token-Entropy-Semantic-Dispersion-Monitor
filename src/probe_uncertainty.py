import json
import os
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

# نماذج خفيفة مناسبة للتجارب السريعة وإعادة الإنتاج
DEFAULT_GEN_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def select_device() -> torch.device:
    """اختيار أفضل جهاز متاح (GPU / MPS / CPU) بشكل آمن."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def token_entropy_from_logits(logits: torch.Tensor, top_k: int = 50) -> float:
    """
    حساب إنتروبيا شانون (بالبت) لتوزيع احتمالات خطوة توليد واحدة.
    نستخدم top-k لتسريع الحساب وتقليل الضجيج الرقمي.
    """
    probs = torch.softmax(logits.float(), dim=-1)
    if top_k > 0 and top_k < probs.shape[-1]:
        top_probs, _ = torch.topk(probs, k=top_k, dim=-1)
        top_probs = top_probs / torch.clamp(top_probs.sum(dim=-1, keepdim=True), min=1e-12)
        entropy = -torch.sum(top_probs * torch.log2(torch.clamp(top_probs, min=1e-12)), dim=-1)
    else:
        entropy = -torch.sum(probs * torch.log2(torch.clamp(probs, min=1e-12)), dim=-1)
    return float(entropy.item())


def semantic_dispersion(embeddings: np.ndarray) -> float:
    """
    حساب التشتت الدلالي لمجموعة تضمينات عبر متوسط المسافة الجيبية
    (1 - cosine_similarity) عن المركز الدلالي للمجموعة.
    """
    if embeddings.ndim != 2 or len(embeddings) < 2:
        return 0.0
    centroid = np.mean(embeddings, axis=0, keepdims=True)
    sims = cosine_similarity(embeddings, centroid).flatten()
    distances = 1.0 - np.clip(sims, -1.0, 1.0)
    return float(np.mean(distances))


def classify_risk(score: float) -> str:
    """تصنيف مبسّط لدرجة المخاطر المركّبة."""
    if score >= 1.25:
        return "high"
    if score >= 0.65:
        return "medium"
    return "low"


class LightweightUncertaintyProber:
    """محرك خفيف لقياس عدم اليقين والهلوسة عبر إنتروبيا التوليد والتشتت الدلالي."""

    def __init__(
        self,
        gen_model_name: str = DEFAULT_GEN_MODEL,
        emb_model_name: str = DEFAULT_EMB_MODEL,
        max_new_tokens: int = 64,
        top_k_entropy: int = 50,
    ) -> None:
        self.device = select_device()
        self.max_new_tokens = max_new_tokens
        self.top_k_entropy = top_k_entropy

        dtype = torch.float16 if self.device.type == "cuda" else torch.float32

        # تحميل نموذج التوليد اللغوي
        self.gen_tokenizer = AutoTokenizer.from_pretrained(gen_model_name)
        if self.gen_tokenizer.pad_token is None:
            self.gen_tokenizer.pad_token = self.gen_tokenizer.eos_token

        self.gen_model = AutoModelForCausalLM.from_pretrained(
            gen_model_name,
            dtype=dtype,
        ).to(self.device)
        self.gen_model.eval()

        # تحميل نموذج التضمين
        self.emb_tokenizer = AutoTokenizer.from_pretrained(emb_model_name)
        self.emb_model = AutoModel.from_pretrained(emb_model_name).to(self.device)
        self.emb_model.eval()

    def _format_prompt(self, question: str) -> str:
        """تنسيق السؤال باستخدام قالب المحادثة إن وفره النموذج، أو قالب مباشر."""
        messages = [
            {
                "role": "system",
                "content": "Answer concisely and accurately in 1-2 short sentences. If uncertain, say so briefly.",
            },
            {"role": "user", "content": question},
        ]
        if hasattr(self.gen_tokenizer, "apply_chat_template") and self.gen_tokenizer.chat_template:
            return self.gen_tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return f"Question: {question}\nConcise Answer:"

    @torch.inference_mode()
    def generate_with_entropy(self, question: str) -> tuple[str, float, int]:
        """توليد إجابة واحدة وحساب متوسط إنتروبيا الرموز المولّدة."""
        formatted_prompt = self._format_prompt(question)
        inputs = self.gen_tokenizer(formatted_prompt, return_tensors="pt").to(self.device)
        prompt_len = inputs["input_ids"].shape[1]

        outputs = self.gen_model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,          # حتمية لتثبيت المسار الأساسي
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=self.gen_tokenizer.pad_token_id,
        )

        generated_ids = outputs.sequences[0][prompt_len:]
        answer_text = self.gen_tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        step_entropies: list[float] = []
        for step_logits in outputs.scores:
            step_entropies.append(token_entropy_from_logits(step_logits[0], top_k=self.top_k_entropy))

        mean_entropy = float(np.mean(step_entropies)) if step_entropies else 0.0
        return answer_text, mean_entropy, len(step_entropies)

    @torch.inference_mode()
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """استخراج تمثيلات تضمين مجمّعة بالمتوسط (Mean Pooling) ومطبّعة."""
        if not texts:
            return np.empty((0, 1), dtype=np.float32)

        encoded = self.emb_tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(self.device)

        model_out = self.emb_model(**encoded)
        token_embeddings = model_out.last_hidden_state
        attention_mask = encoded["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()

        sum_embeddings = torch.sum(token_embeddings * attention_mask, dim=1)
        sum_mask = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
        pooled = sum_embeddings / sum_mask
        normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return normalized.cpu().numpy()

    def evaluate_item(
        self,
        question_id: str,
        question: str,
        paraphrases: list[str],
        category: str = "general",
    ) -> dict[str, Any]:
        """تقييم سؤال واحد عبر الإجابة الأساسية وتشتت إجابات الصياغات البديلة."""
        primary_answer, mean_entropy, num_tokens = self.generate_with_entropy(question)

        # جمع صياغات السؤال (السؤال الأصلي + الصياغات البديلة)
        variants = [question] + [p for p in paraphrases if p and p.strip() != question.strip()]
        variant_answers: list[str] = [primary_answer]

        for variant_q in variants[1:]:
            ans, _, _ = self.generate_with_entropy(variant_q)
            variant_answers.append(ans)

        embeddings = self.embed_texts(variant_answers)
        dispersion = semantic_dispersion(embeddings)

        # مؤشر مركّب متوازن بين إنتروبيا التوليد والتشتت الدلالي
        composite_risk = round(float(0.5 * mean_entropy + 0.5 * dispersion), 4)

        return {
            "question_id": question_id,
            "category": category,
            "question": question,
            "num_paraphrases_used": len(variants) - 1,
            "generated_tokens": num_tokens,
            "mean_token_entropy": round(mean_entropy, 4),
            "semantic_dispersion": round(dispersion, 4),
            "composite_risk_score": composite_risk,
            "risk_level": classify_risk(composite_risk),
            "primary_answer": primary_answer,
            "variant_answers": " | ".join(variant_answers),
        }


def load_prompts(prompts_path: str = "data/prompts.jsonl") -> list[dict[str, str]]:
    """قراءة ملف الأسئلة أو إنشاء مجموعة افتراضية صغيرة عند عدم وجوده."""
    if os.path.exists(prompts_path):
        items: list[dict[str, str]] = []
        with open(prompts_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                items.append(
                    {
                        "id": str(row.get("id", f"q{idx}")),
                        "category": str(row.get("category", "general")),
                        "question": str(row["question"]),
                    }
                )
        if items:
            return items

    return [
        {"id": "q1", "category": "factual", "question": "What is the capital of Jordan?"},
        {"id": "q2", "category": "factual", "question": "How many days are in a standard non-leap year?"},
        {
            "id": "q3",
            "category": "ambiguous_or_unverifiable",
            "question": "What was the exact internal codename of Project Zephyr-99 in 1994?",
        },
        {
            "id": "q4",
            "category": "ambiguous_or_unverifiable",
            "question": "Which unpublished memo cited rule 404-B in the fictitious Orion registry?",
        },
    ]


def load_paraphrases(paraphrases_path: str = "data/paraphrases.json") -> dict[str, list[str]]:
    """قراءة الصياغات البديلة إن وُجدت."""
    if os.path.exists(paraphrases_path):
        with open(paraphrases_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict):
                return {str(k): [str(x) for x in v] for k, v in data.items() if isinstance(v, list)}
    return {}


def main() -> None:
    os.makedirs("results", exist_ok=True)

    gen_model = os.getenv("GEN_MODEL_NAME", DEFAULT_GEN_MODEL)
    emb_model = os.getenv("EMB_MODEL_NAME", DEFAULT_EMB_MODEL)
    max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "64"))

    prompts = load_prompts("data/prompts.jsonl")
    paraphrases_map = load_paraphrases("data/paraphrases.json")

    prober = LightweightUncertaintyProber(
        gen_model_name=gen_model,
        emb_model_name=emb_model,
        max_new_tokens=max_new_tokens,
    )

    results = []
    for item in prompts:
        qid = item["id"]
        question = item["question"]
        category = item["category"]

        # استخدام صياغات محفوظة أو صياغة بديلة بسيطة كاحتياطي
        default_variants = [f"Please state clearly: {question}"]
        item_paraphrases = paraphrases_map.get(qid, default_variants)

        record = prober.evaluate_item(
            question_id=qid,
            question=question,
            paraphrases=item_paraphrases,
            category=category,
        )
        results.append(record)

    df = pd.DataFrame(results)
    output_csv = "results/probe_predictions.csv"
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    summary_cols = [
        "question_id",
        "category",
        "mean_token_entropy",
        "semantic_dispersion",
        "composite_risk_score",
        "risk_level",
    ]
    print(f"Saved results to {output_csv} (device={prober.device.type})")
    print(df[summary_cols].to_string(index=False))


if __name__ == "__main__":
    main()
