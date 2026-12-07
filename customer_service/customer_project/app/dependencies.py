"""

统一定义服务层的组件
ChatService组件
"""
from typing import Annotated

from fastapi import Depends, Header
from sqlalchemy.ext.asyncio import AsyncSession

from customer_project.app.schemas import CurrentUser
from customer_project.app.services.admin import HandoffService
from customer_project.app.services.auth import require_authorized_user
from customer_project.app.services.chat import ChatService
from customer_project.infrastructure.db import get_async_session

SessionDep = Annotated[AsyncSession, Depends(get_async_session)]


def get_chat_service(session: SessionDep):
    return ChatService(session)


ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]


def require_user_role(authorization: Annotated[str | None, Header()] = None) -> CurrentUser:
    return require_authorized_user(authorization, "user")


UserDep = Annotated[CurrentUser, Depends(require_user_role)]


def get_handoff_service(session: SessionDep):
    return HandoffService(session)


HandoffServiceDep = Annotated[HandoffService, Depends(get_handoff_service)]


def require_staff_role(authorization: Annotated[str | None, Header()] = None) -> CurrentUser:
    return require_authorized_user(authorization, "staff")


StaffDep = Annotated[CurrentUser, Depends(require_staff_role)]


def require_admin_role(authorization: Annotated[str | None, Header()] = None) -> CurrentUser:
    return require_authorized_user(authorization, "admin")


AdminDep = Annotated[CurrentUser, Depends(require_admin_role)]
