"""
用户身份认证：
1. 是否携带令牌
2. 用户角色是哪一种
"""
import jwt
from fastapi import HTTPException, status

from customer_project.app.schemas import CurrentUser
from customer_project.common.settings import get_settings


def require_authorized_user(authorization: str | None, *roles: str) -> CurrentUser:
    # 1. 校验令牌 是否为空以及合法 401(未认证)
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="未携带有效令牌")

    # 2. 截取令牌
    access_token = authorization.split(" ", 1)[1]

    # 3. 根据令牌解密
    current_user = decode_token(access_token)
    if current_user.role not in roles:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="当前用户无权访问")

    return current_user


def decode_token(access_token: str) -> CurrentUser:
    """
    职责：解析令牌获取用户信息
    jwt:加密、解密【加密算法、秘钥】
    :param access_token:
    :return:
    """

    user_info_dict = jwt.decode(access_token, key=get_settings().jwt_secret, algorithms=[get_settings().jwt_algorithm])

    # 电商服务签发的角色名与本服务不同，统一映射成客服服务的角色名
    role = user_info_dict.get("role")
    role_aliases = {"customer": "user", "agent": "staff"}
    if role in role_aliases:
        user_info_dict["role"] = role_aliases[role]

    return CurrentUser.model_validate(user_info_dict)


def encode_token(user: CurrentUser) -> str:
    """
    职责：根据用户信息生成令牌
    :param user:
    :return:
    """

    token = jwt.encode(user.model_dump(), get_settings().jwt_secret, algorithm=get_settings().jwt_algorithm)

    return token
