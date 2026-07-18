from dotenv import load_dotenv

load_dotenv()

import nonebot
from nonebot.adapters.onebot.v11 import Adapter as OneBotV11Adapter

nonebot.init(driver="~fastapi")

driver = nonebot.get_driver()
driver.register_adapter(OneBotV11Adapter)
nonebot.load_plugin("src.yuki.plugin")

if __name__ == "__main__":
    nonebot.run()
