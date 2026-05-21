#!/usr/bin/env python3
"""
YouTube Analyzer — Interface de linha de comando.

Uso:
    python main.py --url <URL_DO_VIDEO>
    python main.py --url <URL_DO_VIDEO> --output markdown
    python main.py --url <URL_DO_VIDEO> --no-cache
    python main.py --serve
"""

import argparse
import json
import sys
from pathlib import Path

from loguru import logger

# Remove o handler padrão e configura com formato mais limpo
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
    level="INFO",
)
logger.add(
    "data/logs/analyzer.log",
    rotation="10 MB",
    retention="7 days",
    level="DEBUG",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="YouTube Analyzer — Análise de satisfação com IA local."
    )
    parser.add_argument(
        "--url",
        type=str,
        help="URL ou ID do vídeo do YouTube a analisar.",
    )
    parser.add_argument(
        "--output",
        choices=["json", "markdown"],
        default="json",
        help="Formato do relatório de saída (padrão: json).",
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Caminho para salvar o relatório (ex: relatorio.md).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignora o cache e força nova coleta de comentários.",
    )
    parser.add_argument(
        "--cluster-method",
        choices=["kmeans", "hdbscan"],
        default="kmeans",
        help="Método de clusterização (padrão: kmeans).",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="pt",
        help="Idioma dos comentários a considerar (padrão: pt).",
    )
    parser.add_argument(
        "--no-language-filter",
        action="store_true",
        help="Desativa o filtro de idioma e analisa todos os comentários.",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Inicia o servidor FastAPI em vez de analisar um vídeo.",
    )
    return parser.parse_args()


def run_cli(args):
    from api.routes import run_pipeline
    from api.routes import AnalyzeRequest
    from reporter.report_generator import ReportGenerator

    request = AnalyzeRequest(
        url=args.url,
        use_cache=not args.no_cache,
        cluster_method=args.cluster_method,
        filter_language=not args.no_language_filter,
        target_language=args.language,
    )

    logger.info(f"Iniciando análise: {args.url}")
    report = run_pipeline(request)

    reporter = ReportGenerator()

    if args.output == "markdown":
        output = reporter.to_markdown(report)
    else:
        output = reporter.to_json(report)

    if args.save:
        save_path = Path(args.save)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(output, encoding="utf-8")
        logger.success(f"Relatório salvo em: {save_path.resolve()}")
    else:
        print("\n" + output)

    # Resumo rápido no terminal
    score    = report["score"]["final_score"]
    category = report["score"]["category"]
    title    = report["video"]["title"]

    print("\n" + "=" * 60)
    print(f"  Vídeo   : {title}")
    print(f"  Score   : {score}/100")
    print(f"  Categoria: {category}")
    print("=" * 60 + "\n")


def run_server():
    import uvicorn
    logger.info("Iniciando servidor FastAPI em http://localhost:8000")
    logger.info("Documentação disponível em http://localhost:8000/docs")
    uvicorn.run(
        "api.routes:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )


def main():
    # Garante que os diretórios de dados existem
    for directory in ["data/cache", "data/vector_store", "data/logs"]:
        Path(directory).mkdir(parents=True, exist_ok=True)

    args = parse_args()

    if args.serve:
        run_server()
        return

    if not args.url:
        logger.error("Informe uma URL com --url ou use --serve para iniciar a API.")
        sys.exit(1)

    try:
        run_cli(args)
    except ConnectionError as e:
        logger.error(str(e))
        sys.exit(1)
    except ValueError as e:
        logger.error(str(e))
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("Análise interrompida pelo usuário.")
        sys.exit(0)


if __name__ == "__main__":
    main()