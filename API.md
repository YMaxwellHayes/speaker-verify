# Speaker Verify API 接口文档

默认本地启动地址：`http://localhost:8765`

网页 Demo：`http://localhost:8765/ui`

---

## 接口概览

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/tasks` | 提交音频 URL 列表进行检测 |
| GET  | `/tasks/{task_id}` | 查询任务状态与结果 |
| GET  | `/audio/{task_id}/{filename}` | 检测完成后的音频在线试听代理 |
| GET  | `/health` | 服务健康检查 |

---

## 1. 提交检测

### 请求

```
POST /tasks
Content-Type: application/json
```

```json
{
  "group_id": "demo-001",
  "audio_urls": [
    "https://example.com/audio/001.mp3",
    "https://example.com/audio/002.mp3"
  ],
  "level": 1
}
```

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| group_id   | string   | 否 | 任意标识字符串，仅用于展示，不参与判定，默认 `"default"` |
| audio_urls | string[] | ✅ | 音频公网直链，最多 500 条，支持 MP3/WAV/FLAC/M4A/OGG/OPUS |
| level      | int      | 否 | 检测严格度 1/2/3，默认 1（见 [README](./README.md#检测等级)） |
| threshold  | float    | 否 | 手动覆盖余弦相似度阈值，优先于 `level` 默认值 |

### 响应（202）

```json
{
  "task_id": "dd7a64454f3a48c192619755b2608b38",
  "group_id": "demo-001",
  "status": "pending",
  "total": 2,
  "processed": 0,
  "result": null,
  "error": null
}
```

拿到 `task_id` 后通过 `GET /tasks/{task_id}` 轮询结果。

---

## 2. 查询任务结果

```
GET /tasks/{task_id}
```

### 处理中

```json
{
  "task_id": "dd7a64454f3a48c192619755b2608b38",
  "group_id": "demo-001",
  "status": "running",
  "total": 20,
  "processed": 8,
  "result": null,
  "error": null
}
```

### 完成（声纹一致）

```json
{
  "task_id": "...",
  "group_id": "demo-001",
  "status": "done",
  "total": 20,
  "processed": 20,
  "result": {
    "metadata": {
      "verdict": "CONSISTENT",
      "total_files": 20,
      "usable_files": 20,
      "anomalous_files": 0,
      "threshold_used": 0.35,
      "model": "pyannote/embedding"
    },
    "anomalous_urls": [],
    "anomalous_details": [],
    "files": [
      {
        "url": "/audio/dd7a64454f3a48c192619755b2608b38/abc123.mp3",
        "duration_seconds": 6.2,
        "similarity_to_centroid": 0.82,
        "confidence_score": 98.5,
        "is_anomaly": false,
        "verdict": "同一人",
        "flags": []
      }
    ]
  },
  "error": null
}
```

### 完成（声纹异常）

```json
{
  "status": "done",
  "result": {
    "metadata": {
      "verdict": "INCONSISTENT",
      "anomalous_files": 3,
      "threshold_used": 0.35,
      "model": "pyannote/embedding"
    },
    "anomalous_urls": ["/audio/.../xxx.mp3"],
    "anomalous_details": [
      {
        "url": "/audio/.../xxx.mp3",
        "similarity": 0.0892,
        "confidence": 0.5,
        "flags": ["below_threshold", "dbscan_outlier"]
      }
    ],
    "files": [...]
  }
}
```

### 失败

```json
{
  "status": "failed",
  "error": "有效音频不足（1 条），无法构建声纹基准",
  "result": null
}
```

| 错误信息 | 原因 |
|---------|------|
| `音频链接已失效` | 提交的 URL 全部 403/404 |
| `全部音频下载失败` | 其他网络原因导致下载全失败 |
| `有效音频不足（X 条），无法构建声纹基准` | 可用音频数量不足，无法做声纹比对 |

---

## 3. 在线试听音频

检测完成后，`files[].url` 与 `anomalous_details[].url` 是同源的本地代理路径，直接用 `<audio>` 标签或 curl 即可访问，不会过期。

```html
<audio controls src="http://localhost:8765/audio/{task_id}/{filename}"></audio>
```

> 音频文件默认保留 **6 小时**（环境变量 `SV_AUDIO_TTL` 可调），超时后自动清理。

---

## 4. 健康检查

```
GET /health
```

```json
{ "status": "ok", "hf_token_loaded": true }
```

---

## 状态枚举

### status

| 值 | 说明 |
|----|------|
| pending | 排队等待中 |
| running | 处理中 |
| done    | 完成 |
| failed  | 失败 |

### verdict

| 值 | 说明 |
|----|------|
| CONSISTENT    | 所有录音为同一人 |
| INCONSISTENT  | 存在异常录音（不同人） |
| INDETERMINATE | 有效音频不足，无法判断（会以 `status=failed` 返回） |

### flags

| flag | 含义 |
|------|------|
| below_threshold | 相似度低于阈值 |
| dbscan_outlier  | 聚类算法判定为离群点 |
| low_confidence  | 有效人声时长 < 1.5s，结果可信度较低 |
| silent          | 音频为静音，已跳过 |
| too_short       | 有效人声 < 0.5s，已跳过 |
| error           | 文件下载或加载失败，已跳过 |

---

## 关键返回字段

| 字段 | 说明 |
|------|------|
| `metadata.verdict`         | 整体判定 |
| `metadata.threshold_used`  | 当前使用的余弦相似度阈值 |
| `metadata.total_files`     | 输入音频总数 |
| `metadata.usable_files`    | 实际进入声纹比对的音频数量 |
| `metadata.anomalous_files` | 异常音频数量 |
| `anomalous_urls`           | 异常录音本地试听 URL 列表 |
| `anomalous_details`        | 异常录音详细信息（相似度、置信度、flags） |
| `files[].url`              | 本地试听 URL |
| `files[].similarity_to_centroid` | 与整体声纹的余弦相似度（0–1） |
| `files[].confidence_score` | 置信度百分比（0–100） |
| `files[].is_anomaly`       | 是否异常 |
| `files[].flags`            | 异常标签 |

---

## 调用示例

### JavaScript

```javascript
const { task_id } = await fetch('http://localhost:8765/tasks', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    group_id: 'demo-001',
    audio_urls: ['https://example.com/a.mp3', 'https://example.com/b.mp3'],
  }),
}).then(r => r.json())

const poll = async () => {
  const data = await fetch(`http://localhost:8765/tasks/${task_id}`).then(r => r.json())
  if (data.status === 'done') {
    console.log(data.result.metadata.verdict)
    console.log('异常音频:', data.result.anomalous_urls)
  } else if (data.status === 'failed') {
    console.error(data.error)
  } else {
    setTimeout(poll, 3000)
  }
}
poll()
```

### Python

```python
import time, requests

r = requests.post('http://localhost:8765/tasks', json={
    'group_id': 'demo-001',
    'audio_urls': ['https://example.com/a.mp3', 'https://example.com/b.mp3'],
}).json()
task_id = r['task_id']

while True:
    r = requests.get(f'http://localhost:8765/tasks/{task_id}').json()
    if r['status'] == 'done':
        print('verdict:', r['result']['metadata']['verdict'])
        break
    if r['status'] == 'failed':
        print('失败:', r['error'])
        break
    time.sleep(3)
```

### curl

```bash
curl -X POST http://localhost:8765/tasks \
  -H "Content-Type: application/json" \
  -d '{"group_id":"demo-001","audio_urls":["https://example.com/a.mp3","https://example.com/b.mp3"]}'

curl http://localhost:8765/tasks/{task_id} | python3 -m json.tool
```

---

## 网页 Demo

访问 `http://localhost:8765/ui`：粘贴音频 URL（一行一个）、选检测严格度，提交后实时进度、异常/正常音频两栏在线试听对比。

---

## 注意事项

- 单次提交最多 **500 条**音频
- 下载失败的音频自动跳过，不影响整体检测
- 任务结果**内存存储**，服务重启后历史任务丢失
- 试听音频本地缓存默认 **6 小时**后自动清理
- 处理时间约 **每 10 条音频 1–2 分钟**（2 核机器，串行推理）
- 建议轮询间隔 **3 秒**
