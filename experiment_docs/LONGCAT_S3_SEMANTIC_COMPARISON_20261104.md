# S3 v1 与 LongCat semantic 对比

## 结论

两条支路的输入 tokenizer 采样率都是 16 kHz。当前 Dream-GSR 数据管线使用 24 kHz，因此接入任一支路时都需要 24→16 kHz 重采样；LongCat 解码器可以输出 24 kHz，但这不改变 semantic encoder 的 16 kHz 输入要求。

| 项目 | S3Tokenizer v1（当前 SenSE/Dream 支路） | LongCat semantic |
|---|---:|---:|
| tokenizer 输入采样率 | 16 kHz | 16 kHz |
| 项目音频采样率 | 24 kHz，内部重采样到 16 kHz | 24 kHz，内部重采样到 16 kHz |
| token 帧率 | 50 Hz | 约 16.67 Hz |
| token 间隔 | 20 ms | 约 60 ms |
| 10 秒 token 数 | 500 | 167（按当前边界规则） |
| semantic 码本大小 | 4096，ID 0–4095 | 8192，ID 0–8191 |
| semantic embedding 维度 | 1280 | 1280 |
| 前端 | S3 log-Mel，128 维 | 16 kHz、25 ms 窗、10 ms 移，80 维 Fbank；时间 stride=2×3 |

LongCat 的 10 秒长度计算为：Fbank 998 帧 → 第一个卷积下采样 499 帧 → 第二个卷积下采样 167 帧。短音频边界会使长度按卷积公式取整，因此不能简单用 `时长×16.67` 对所有样本取整。

只比较 semantic 支路时，LongCat 的完整 codec acoustic 分支不计入上表。完整 LongCat codec 另有 3 个 acoustic codebook，每个大小为 90，和 semantic codebook 是不同的通路。

按码本容量计算的名义上限信息率约为 S3 `50×log2(4096)=600 bit/s`，LongCat semantic `16.67×log2(8192)≈217 bit/s`。这只是码本容量上限，不等于实际语义熵。

## 接入影响

LongCat semantic 序列约为 S3 的三分之一，不能直接替换当前 50 Hz 的 Dream/SenSE 输入。需要新增 adapter 和对应训练配置，明确采用 16.67 Hz 的新序列长度，或将 LongCat token 显式上采样到现有 50 Hz 条件网格；现有 S3 配置和 checkpoint 保持不变。
