# tests/test_openrouter.py
import httpx
import json
import re
import time
from dotenv import load_dotenv
import os

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")

CANDIDATOS = [
    "nvidia/nemotron-3-nano-30b-a3b:free",
    "openai/gpt-oss-120b:free",
    "arcee-ai/trinity-large-thinking:free",
]

PROMPT = """\
Você é um especialista em análise de sentimento de comentários do YouTube.

Comentários do cluster (13 comentários no total):
- Adorei o vídeo! Muito bem explicado como sempre.
- Conteúdo excelente, mas o preço do Cursor tá pesado demais pra quem tá começando.
- Migrei pro Cursor há 3 meses e não me arrependo, vale cada centavo.
- Que saudade do VSCode, pelo menos era de graça...
- Lucas sempre entregando conteúdo de qualidade, obrigado!
- O patrocínio ficou meio forçado nesse vídeo, deu pra perceber.
- Usei o cupom e tô amando, produtividade nas alturas.

Responda APENAS com um objeto JSON válido, sem texto antes ou depois, sem markdown, sem blocos de código.
Use exatamente esta estrutura:

{"sentiment": "misto", "sentiment_score": 0.65, "intensity": "alto", "irony_detected": false, "main_topics": ["tema1", "tema2"], "positive_aspects": ["aspecto1"], "negative_aspects": ["aspecto1"], "summary": "Resumo em uma frase."}

Regras:
- sentiment deve ser exatamente um de: positivo, negativo, neutro, misto
- sentiment_score deve ser float entre 0.0 e 1.0
- intensity deve ser exatamente um de: alto, medio, baixo
- irony_detected deve ser true ou false
- Todos os textos em português
"""


def testar(model: str) -> dict:
    inicio = time.time()
    try:
        response = httpx.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/youtube-analyzer",
                "X-Title": "YouTube Analyzer",
            },
            json={
                "model": model,
                "messages": [{"role": "user", "content": PROMPT}],
                "temperature": 0.1,
            },
            timeout=60,
        )
        elapsed = time.time() - inicio
        data = response.json()

        if "error" in data:
            return {"model": model, "ok": False, "motivo": data["error"]["message"][:80], "tempo": elapsed}

        content = data["choices"][0]["message"]["content"].strip()

        match = re.search(r"\{.*\}", content, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group())
                return {"model": model, "ok": True, "json_ok": True, "tempo": elapsed, "resposta": parsed}
            except Exception:
                pass

        return {"model": model, "ok": True, "json_ok": False, "tempo": elapsed, "resposta": content}

    except httpx.TimeoutException:
        return {"model": model, "ok": False, "motivo": "TIMEOUT", "tempo": time.time() - inicio}
    except Exception as e:
        return {"model": model, "ok": False, "motivo": str(e)[:80], "tempo": time.time() - inicio}


print("Testando candidatos com prompt real de análise de sentimento...\n")
print("=" * 65)

for modelo in CANDIDATOS:
    print(f"\nModelo : {modelo}")
    r = testar(modelo)
    print(f"Tempo  : {r['tempo']:.1f}s")

    if r["ok"]:
        print(f"JSON   : {'válido' if r['json_ok'] else 'inválido'}")
        print(f"Resposta:")
        print(json.dumps(r["resposta"], ensure_ascii=False, indent=2))
    else:
        print(f"Erro   : {r.get('motivo', 'desconhecido')}")

    print("-" * 65)
    time.sleep(1)