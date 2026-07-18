"""NoneBot 插件入口，只通过导入注册监听器与生命周期钩子。"""

from . import app as _app
from . import message as _message

__all__ = []
