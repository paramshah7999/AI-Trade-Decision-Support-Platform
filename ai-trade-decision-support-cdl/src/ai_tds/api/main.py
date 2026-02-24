from __future__ import annotations
from fastapi import FastAPI
from ai_tds.logging_conf import configure_logging
from ai_tds.api.routes import router

configure_logging()

app = FastAPI(title="AI Trade Decision Support Platform (CDL Props)", version="0.1.0")
app.include_router(router)
