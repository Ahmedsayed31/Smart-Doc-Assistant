from typing import Container
from fastapi import Request
from app.core import container


def get_container(request : Request)-> Container:
    return request.app.state.container
