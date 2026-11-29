from flask import Flask
from flask_cors import CORS
from flasgger import Swagger

from app.clients import ServiceClients
from app.config import Config
from app.pipeline import SchedulingPipeline


def create_app(parser=None, clients=None, config=Config):
    """parser: ScheduleParser đã nạp (None khi test hoặc trước khi nạp model)."""
    app = Flask(__name__)
    app.json.ensure_ascii = False
    CORS(app)  # chạy trực tiếp khi dev; trong compose FE đi qua API Gateway

    swagger_config = {
        "headers": [],
        "specs": [
            {
                "endpoint": "apispec",
                "route": "/apispec.json",
                "rule_filter": lambda rule: True,
                "model_filter": lambda tag: True,
            }
        ],
        "static_url_path": "/flasgger_static",
        "swagger_ui": True,
        "specs_route": "/api-docs"
    }
    swagger_template = {
        "swagger": "2.0",
        "info": {
            "title": "Text Processing Service",
            "description": "Prompt tiếng Việt -> JSON v2 (Qwen3-0.6B) -> Guardrail, SA, Review -> Scheduling Service (CP-SAT)",
            "version": "2.0.0"
        },
        "basePath": "/",
        "schemes": ["http", "https"]
    }
    Swagger(app, config=swagger_config, template=swagger_template)

    app.pipeline = SchedulingPipeline(parser, clients or ServiceClients(config), config)

    from app.routes import main_bp
    app.register_blueprint(main_bp)
    return app
