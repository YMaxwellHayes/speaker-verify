# Speaker Verify — 声纹一致性检测

判断一批录音是否来自同一个说话人。给一组音频文件（或 URL），跑一遍声纹嵌入 + 聚类，输出哪些录音"疑似不同人"——适用于身份核验、防代考/代练、多轮录音质检等场景。

CLI 工具本地批处理，也可以起一个 FastAPI 服务对外提供接口 + 网页 Demo。

---

## 功能总览

- **命令行批处理**：指向一个目录或文件列表，跑完出 JSON 报告 + 终端彩色表格
- **HTTP 服务**：提交一组音频 URL，异步检测，网页 Demo 可在线试听异常/正常音频对比
- **三档检测严格度**（`--level 1/2/3`）：从"只抓性别/年龄代际级别的显著差异"到"启用说话人分离 + 强制降噪"逐级收紧
- **双模型自动降级**：有 HuggingFace Token 用 `pyannote/embedding`（推荐，192 维，精度更高）；没有自动降级到 `speechbrain/spkrec-ecapa-voxceleb`（无需 Token，纯本地）
- **鲁棒质心 + DBSCAN 双重门控**：不是简单两两比对，而是用去噪后的整体声纹质心做基准，同时用聚类识别离群点，减少单条噪声音频误判

### 算法流水线

```
音频文件 → [加载 16kHz mono] → [VAD 人声检测] → [频谱降噪]
       → [声纹嵌入 192 维特征]
       → [鲁棒质心(2σ 裁剪)] → [余弦相似度 + DBSCAN 聚类]
       → [阈值 + 离群点双重门控] → [JSON 报告 + 异常列表]
```

---

## 命令行使用

```bash
pip install -r requirements.txt

# 处理目录下全部音频
python cli.py -i /path/to/audio --level 1 -o ./output

# 高精度模式（需 HuggingFace Token，注册后到 pyannote/embedding 页面接受协议获取）
python cli.py -i /path/to/audio --level 3 --hf-token hf_xxx -o ./output

# 只处理列表里的文件
python cli.py --file-list paths.txt --level 1 -o ./output
```

| 参数 | 简写 | 说明 |
|------|------|------|
| `--input-dir`   | `-i` | 音频目录（递归扫描） |
| `--file-list`   | `-f` | 文件路径清单 |
| `--output-dir`  | `-o` | 输出目录（`flagged/` 子目录存放异常文件） |
| `--report-path` | `-r` | JSON 报告路径，默认 `report.json` |
| `--level`       | `-l` | 1=宽松 / 2=标准 / 3=严格（自动配置阈值/降噪/说话人分离） |
| `--threshold`   | `-t` | 手动覆盖阈值 |
| `--hf-token`    |      | HuggingFace Token，也可用环境变量 `HF_TOKEN` |
| `--copy-flagged`|      | 复制异常文件而非软链接 |

退出码：`0` 全部一致 / `1` 检测到异常 / `2` 无法判定 / `3` 致命错误

### 检测等级

| 等级 | 阈值（pyannote / ECAPA） | 说话人分离 | 说明 |
|------|------|------|------|
| 1 宽松 | 0.35 / 0.42 | 否 | 仅检测性别、年龄代际等显著声纹差异 |
| 2 标准 | 0.43 / 0.50 | 否 | 在 L1 基础上严格约 10% |
| 3 严格 | 0.51 / 0.58 | 是（需 Token） | 再严格约 10%，启用说话人分离 + 强制降噪 |

> 阈值设计依据（余弦相似度分布，pyannote/embedding 基准）：
> - `< 0.30`：性别/年龄代际特征明显不同
> - `0.30–0.45`：高度可疑
> - `0.45–0.58`：较可疑
> - `0.58+`：同一人合理波动范围

---

## HTTP 服务

```bash
pip install -r requirements.txt -r requirements-api.txt
uvicorn api:app --host 0.0.0.0 --port 8765
```

启动后访问：
- API：`http://localhost:8765`
- 网页 Demo：`http://localhost:8765/ui`

### 提交检测

```bash
curl -X POST http://localhost:8765/tasks \
  -H "Content-Type: application/json" \
  -d '{
    "group_id": "demo-001",
    "audio_urls": ["https://example.com/a.mp3", "https://example.com/b.mp3"],
    "level": 1
  }'
# → {"task_id": "...", "status": "pending", "total": 2, ...}

curl http://localhost:8765/tasks/{task_id}
# → {"status": "done", "result": {"metadata": {"verdict": "CONSISTENT", ...}, ...}}
```

完整接口说明见 [API.md](./API.md)。

### 检测结果说明

| verdict | 含义 |
|----|------|
| `CONSISTENT`    | 全部音频判定为同一人 |
| `INCONSISTENT`  | 存在异常录音（疑似不同人） |
| `INDETERMINATE` | 有效音频不足，无法构建声纹基准（接口层归为 `failed`） |

| flag | 含义 |
|------|------|
| `silent`          | 静音 |
| `too_short`       | 有效人声 < 0.5s |
| `low_confidence`  | 有效人声 < 1.5s，结果可信度低 |
| `below_threshold` | 相似度低于阈值 |
| `dbscan_outlier`  | 聚类离群点 |
| `error`           | 文件加载或解码失败 |

---

## 项目结构

```
speaker-verify/
├── api.py             # FastAPI 服务：任务编排 + 音频代理
├── pipeline.py        # 推理流水线编排（CLI 用）
├── loader.py          # 音频加载（pydub + ffmpeg → torchaudio → soundfile）
├── denoiser.py        # 频谱降噪（noisereduce）
├── vad.py             # 人声检测（webrtcvad + 能量兜底）
├── embedder.py        # 声纹特征（pyannote/embedding 或 ECAPA-TDNN）
├── diarizer.py        # 说话人分离（Level 3 启用）
├── scorer.py          # 余弦相似度 + 鲁棒质心 + DBSCAN
├── reporter.py         # JSON 报告 + rich 终端 + flagged/ 目录
├── cli.py              # 命令行入口
├── static/index.html   # 网页 Demo（单文件，含 CSS/JS）
├── tests/               # pytest 单测
├── README.md
├── API.md
├── requirements.txt       # CLI 依赖
└── requirements-api.txt   # HTTP 服务额外依赖
```

---

## 性能基准（2 核 4 GB CPU）

| 场景 | 耗时 |
|------|------|
| 100 条 × 5s 音频 | 3–5 分钟 |
| 1000 条 × 5s 音频 | 30–50 分钟 |
| 模型首次加载 | 约 30s（首次下载约 300 MB） |

---

## 常见问题

**Q：为什么有音频跑不出结果？**
VAD 后有效人声不足会跳过（`silent` / `too_short`），或全部音频总有效样本 < 2 条时无法构建声纹基准，判定为 `INDETERMINATE`。

**Q：ECAPA-TDNN 和 pyannote/embedding 该用哪个？**
没有 HuggingFace Token 就自动用 ECAPA-TDNN（纯本地，无需网络鉴权），能满足大多数场景；需要更高精度或要用 Level 3 的说话人分离时再申请 Token 切换。

**Q：任务状态存在哪？服务重启会丢吗？**
目前是内存 dict，重启会丢失所有任务状态和音频缓存。生产环境建议替换成 Redis。

**Q：网页 Demo 里的音频链接会过期吗？**
不会。服务端把音频下载到本地后通过 `/audio/{task_id}/{filename}` 同源代理，默认保留 6 小时（`SV_AUDIO_TTL` 可调），不依赖上游签名 URL。

---

## License

MIT
