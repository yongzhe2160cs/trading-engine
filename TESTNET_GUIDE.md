# Bybit Testnet 上手指南

## 第一步：拿 Testnet API Key（3 分钟）

1. 打开 https://testnet.bybit.com
2. 注册/登录（独立账号，与主网无关）
3. 右上角头像 → **API Management** → **Create New Key**
4. 填写：
   - Key Name：`trader-bot`
   - API Key Permissions：勾选 **Contract - Order** + **Contract - Position** + **Read**
   - IP 限制：留空（或填你的 IP）
5. 复制 **API Key** 和 **API Secret**，妥善保存

---

## 第二步：配置项目

```bash
cd /Users/yzmini/Documents/Claude/Projects/trader

# 复制配置模板
cp .env.example .env

# 填入 testnet key（用任意编辑器）
# BYBIT_API_KEY=你的key
# BYBIT_API_SECRET=你的secret
# TESTNET=true
```

---

## 第三步：安装依赖

```bash
pip install -r requirements.txt
```

---

## 第四步：验证连接

```bash
python3 - << 'EOF'
import ccxt, os
from dotenv import load_dotenv
load_dotenv()

ex = ccxt.bybit({
    "apiKey":  os.getenv("BYBIT_API_KEY"),
    "secret":  os.getenv("BYBIT_API_SECRET"),
    "enableRateLimit": True,
    "options": {"defaultType": "linear"},
})
ex.set_sandbox_mode(True)

bal = ex.fetch_balance(params={"type": "unified"})
print(f"✅ 连接成功 | USDT 余额: {bal['USDT']['total']}")

ticker = ex.fetch_ticker("BTC/USDT:USDT")
print(f"✅ 行情正常 | BTC 最新价: ${ticker['last']:,.0f}")
EOF
```

预期输出：
```
✅ 连接成功 | USDT 余额: 10000.0
✅ 行情正常 | BTC 最新价: $xxxxx
```

> Testnet 账户默认有 10,000 USDT 测试资金。不够可在 testnet.bybit.com 领取更多。

---

## 第五步：跑 Backtest（用真实历史数据）

```bash
# 拉取过去 365 天 BTC+ETH 数据并回测（约 2-3 分钟）
python run_backtest.py --symbols BTC/USDT:USDT ETH/USDT:USDT --days 365

# 跳过 Walk-Forward（快速验证）
python run_backtest.py --symbols BTC/USDT:USDT --days 365 --no-wfo
```

结果保存在 `results/` 目录：
- `BTC_USDT_USDT_1h_equity.csv` — 资金曲线
- `BTC_USDT_USDT_1h_wfo.json` — Walk-forward 各折指标

---

## 第六步：无 Key 本地 Dry-run（立即可跑）

```bash
# 用合成数据完整模拟交易循环，打印每一笔订单
python run_dryrun.py --days 90 --equity 10000
```

这会展示机器人实际会向 Bybit 发送什么请求，逐笔打印。

---

## 第七步：在 Testnet 上跑 Forward Test

```bash
# 跑 24 小时 paper trading（按 Ctrl+C 可随时停止）
python run_forward_test.py --duration-hours 24

# 后台跑 48 小时（推荐验证周期）
nohup python run_forward_test.py --duration-hours 48 > logs/forward_test.log 2>&1 &
tail -f logs/forward_test.log
```

每 60 秒 tick 一次（1h 收线），发现信号即自动下单。

---

## 第八步：上线真实交易（风险自负）

**只有在 forward test 达标后再操作：**
- ✅ 正收益
- ✅ 最大回撤 < 10%
- ✅ ≥ 5 笔交易且盈利系数 > 1.2

```bash
# 修改 .env
TESTNET=false
BYBIT_API_KEY=主网_API_KEY
BYBIT_API_SECRET=主网_API_SECRET

# 启动（会要求输入 YES 确认）
python run_live.py
```

---

## 关键参数说明（config/settings.py）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `risk_per_trade` | 1% | 每笔最多亏损 1% 本金 |
| `max_open_trades` | 3 | 最多同时开 3 个仓位 |
| `max_daily_loss` | 3% | 日亏损超 3% 自动停止 |
| `max_total_dd` | 10% | 总回撤超 10% 自动停止 |
| `ema_fast / ema_slow` | 20 / 50 | EMA 均线参数 |
| `atr_sl_mult` | 2.0 | 止损 = 2× ATR |
| `atr_tp_mult` | 3.0 | 止盈 = 3× ATR（R:R = 1.5）|

---

## 常见问题

**Q: Testnet 没有信号怎么办？**  
A: 策略是 1h 级别 EMA 交叉，信号较少（平均每 2-3 周一次）。耐心等待，或改为 15m 时间框架（修改 `TIMEFRAME = "15m"`）。

**Q: 如何调整交易频率？**  
A: 降低 `ema_fast` / `ema_slow`（如 10/30），或换 `TIMEFRAME = "15m"`，信号会更频繁。

**Q: 多品种同时跑？**  
A: `SYMBOLS` 默认已包含 BTC/ETH/SOL，同时监控 3 个，最多开 3 个仓位。

**Q: 查看实时日志？**  
A: 日志文件在 `logs/` 目录，控制台同步输出（Rich 格式）。
