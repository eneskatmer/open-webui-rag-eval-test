#!/usr/bin/env python3
"""
single_user_benchmark.py
Tek kullanıcı yük testi: vLLM API'ye (Open WebUI'yi bypass ederek) doğrudan
streaming istek atar; TTFT, token-bazlı gecikme, toplam süre ve throughput
metriklerini ölçer.
"""

import argparse
import csv
import json
import statistics
import time
from datetime import datetime

import requests


# Performans testi için sabit prompt: modelden rol talimatlı, orijinal ve
# ~1000+ kelimelik bir Türkçe bilimkurgu hikayesi istiyoruz. Amaç, modeli
# maksimum üretim uzunluğuna zorlayıp TTFT/throughput'u yüksek token sayısı
# altında ölçmek. Konu önemli değil, sadece uzunluk ve dil kısıtı önemli.
DEFAULT_PROMPT = (
    "ROL: Kıdemli Edebi Yazar. GÖREV: Yapay zekanın geleceği, otonom cerrahi "
    "robotların etik problemleri ve hasta gizliliği temalı orijinal bir bilimkurgu "
    "hikayesi yaz. KISITLAR: 1) Kesinlikle ve sadece Türkçe yaz, asla başka dile "
    "kayma. 2) Kısa kesme, detaylı betimleme ve diyaloglarla en az 1000 kelime "
    "tamamla. 3) Asla tekrara düşme, olay örgüsünü sürekli ilerlet. 4) Maksimum "
    "kapasiteyi zorla."
)


def run_single_request(url: str, model: str, prompt: str, max_tokens: int, temperature: float) -> dict:
    """Tek bir streaming isteği gönderir ve zamanlama metriklerini toplar."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }

    token_times = []
    full_text = ""
    t_start = time.perf_counter()
    ttft = None

    with requests.post(f"{url}/chat/completions", json=payload, stream=True, timeout=300) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines(decode_unicode=True):
            if not line:
                continue
            if line.startswith("data: "):
                data = line[len("data: "):]
                if data.strip() == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                content = delta.get("content")
                if content:
                    now = time.perf_counter()
                    if ttft is None:
                        ttft = now - t_start
                    token_times.append(now)
                    full_text += content

    t_end = time.perf_counter()
    total_time = t_end - t_start
    approx_tokens = len(token_times)

    inter_token_latencies = [
        token_times[i] - token_times[i - 1] for i in range(1, len(token_times))
    ]

    return {
        "timestamp": datetime.now().isoformat(),
        "ttft_s": round(ttft, 4) if ttft is not None else None,
        "total_time_s": round(total_time, 4),
        "approx_output_tokens": approx_tokens,
        "throughput_tok_s": round(approx_tokens / total_time, 2) if total_time > 0 else 0,
        "avg_inter_token_latency_s": round(statistics.mean(inter_token_latencies), 5) if inter_token_latencies else None,
        "p95_inter_token_latency_s": (
            round(statistics.quantiles(inter_token_latencies, n=20)[18], 5)
            if len(inter_token_latencies) >= 20 else None
        ),
        "response_preview": full_text[:120].replace("\n", " "),
    }


def main():
    parser = argparse.ArgumentParser(description="vLLM tek kullanıcı benchmark testi (TTFT / latency / throughput)")
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1", help="vLLM API base URL")
    parser.add_argument("--model", default="Qwen/Qwen2.5-32B-Instruct-AWQ")
    parser.add_argument("--n", type=int, default=10, help="Kaç istek gönderilecek")
    parser.add_argument("--max-tokens", type=int, default=1600)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="Test için kullanılacak sabit prompt (rol talimatlı, min. 1000 kelime, Türkçe bilimkurgu hikayesi)",
    )
    parser.add_argument("--output", default="single_user_benchmark_results.csv")
    args = parser.parse_args()

    results = []
    print(f"[+] {args.n} istek gönderiliyor -> {args.url}  (model: {args.model})")
    for i in range(args.n):
        print(f"  -> istek {i + 1}/{args.n} ...", end=" ", flush=True)
        try:
            r = run_single_request(args.url, args.model, args.prompt, args.max_tokens, args.temperature)
            results.append(r)
            print(f"TTFT={r['ttft_s']}s  total={r['total_time_s']}s  throughput={r['throughput_tok_s']} tok/s")
        except Exception as e:
            print(f"HATA: {e}")

    if not results:
        print("Hiç başarılı istek alınamadı, çıkılıyor.")
        return

    keys = results[0].keys()
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(results)

    ttfts = [r["ttft_s"] for r in results if r["ttft_s"] is not None]
    totals = [r["total_time_s"] for r in results]
    throughputs = [r["throughput_tok_s"] for r in results]

    print("\n=== ÖZET ===")
    print(f"İstek sayısı         : {len(results)}")
    print(f"TTFT ortalama        : {statistics.mean(ttfts):.3f} s")
    if len(ttfts) >= 20:
        print(f"TTFT p95             : {statistics.quantiles(ttfts, n=20)[18]:.3f} s")
    else:
        print(f"TTFT min / max       : {min(ttfts):.3f} / {max(ttfts):.3f} s")
    print(f"Toplam süre ortalama : {statistics.mean(totals):.3f} s")
    print(f"Throughput ortalama  : {statistics.mean(throughputs):.1f} tok/s")
    print(f"Sonuçlar kaydedildi  : {args.output}")


if __name__ == "__main__":
    main()
