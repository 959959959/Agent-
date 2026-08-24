# /fashion-live-clip

把服装直播素材按音频优先策略剪成一条可追溯的完整短片。支持单商品和最多三个关联商品组成的穿搭组合，并在有原始证据时保留金句、价格或行动指令。

## 必须满足

- 至少包含一个展示衣服片段。
- 每个任务只生成一条最终成片；候选片段池仅用于内部规划。
- 正式成片必须不少于 8 秒，目标时长为 10～16 秒，上限为 60 秒；有效内容不足 8 秒时不能生成正式成片。
- 内容优先级为商品细节、金句、价格、CTA。禁止用已丢弃的废话或无关内容补时长。
- 允许单商品，或同一穿搭组合中最多三个关联商品。穿搭组合内每个商品必须有完整口播单元并在画面中可见。
- 每个内容单元不少于 1 秒。
- 展示衣服的视觉片段少于 3 秒时不计为有效展示片段；只拼接 3 秒及以上的完整展示区间。
- 步骤6必须确认画面中的商品与当前口播商品相同，或属于已确认的同一穿搭组合，并且当前讲解商品可见。
- 同商品但细节没有逐句对应时仍可通过；细节对齐只用于候选画面排序。
- 禁止用拆盒、包装、空手、纯人物或其他未展示商品的素材兜底。合格的同商品或同穿搭画面不足时允许重复使用。
- 每条字幕最多 12 个字符，优先按标点、连接词和语义边界断句。
- 正式成片必须有字幕、BGM 和转场。可编辑花字暂时禁用并从旧草稿中清理。
- 最终方案由步骤3上下文证据、步骤4自动分类和机器质检直接确认，不暂停等待人工审核；保存自动决策快照供追溯。
- 所有商品、价格和字幕事实必须能追溯到原素材。

## 禁止

- 禁止随机抽取片段兜底。
- 禁止虚构商品、价格或功效。
- 禁止把不相关商品合并为同一穿搭组合。
- 禁止在花字关闭时写入花字轨道。
- 禁止绕过正式质量门禁。

## 失败策略

- 模型输出格式错误或覆盖率不足时允许受控重试。
- 素材确实缺少必需内容时停止并说明缺少的类别。
- 成片已经生成但剪映弹窗未关闭时，保护成片并只恢复编辑器。

## Selection contract

- Detect the start of a take from the first product-specific selling point (fabric, material, fit, workmanship, detail, wearing effect or styling), keeping only a short lead-in.
- Detect the end at the semantic end of the product explanation. A numbered link, "上链接", "上车", "拍下" or "下单" is evidence of a closing handoff only when the sentence is classified as the closing price/CTA segment; an intermediate CTA inside continuing product explanation must not terminate the take. Speech after the explanation or closing handoff is never part of the take.
- Price and gift information may remain when directly attached to the product explanation. The end is inferred from ASR/visual/category transitions, never from a source-specific fixed time range.
- Apply the same boundary policy to every source: a sentence classified as discard is a hard cut and must never be reintroduced by a timestamp gap merge.
- Step 3 rejected ranges remain explicit hard barriers in step 4. Cut padding, lexical boundary closure, continuous-product overrides and visual overrides may not cross them.
- A duration-only rejected tail may complete the immediately preceding retained sentence; any tail also rejected as interaction, filler or another policy reason remains a hard barrier.
- A Qwen multimodal-approved garment display may survive a low text score when product footage covers at least 65% of the retained sentence, but never when step 3 rejected that sentence.
- Merge only adjacent selected sentences with at most 500 ms of silence. Separate selected ranges are valid and are concatenated on the output timeline.
- After the opening is chosen, arrange retained source ranges in increasing source time to minimize product and motion discontinuity.
- Merge same-category retained ranges that are source-contiguous, so no encoded-media seam can split a spoken word or sentence.
- Before a hard filler barrier, drop an unstable trailing connective clause when its last syllable cannot be retained safely. The final retained range may extend through a small untranscribed source tail.
- Reapply task-local Qwen audio boundary reviews from `step4_audio_boundary_overrides.json`; these audited clean ranges override uncertain word timestamps and remain traceable in step 4 metadata.
- Step 4 must render temporary audio trials and ask the configured Qwen audio model to audit every selected clip. If a boundary starts/ends mid-sentence or contains spoken residue, search nearby word-aligned starts and semantic ends, re-render, and re-audit until both sides pass.
- Cache automatic reviews by source-audio SHA-256. In strict production mode, failure to find a clean boundary within the configured trial budget blocks all draft writes.

## Current production profile

- The default production profile is audio-first and builds one final video from product detail, quote, price and CTA units in that priority order.
- A task may use one product or one verified outfit group containing at most three related items.
- Product identity and valid garment display are blocking gates. Detail-level sentence/visual alignment is ranking-only.
- Opening recommendation flower text is disabled and cleaned from existing drafts.
- At every selected boundary between different source clips, attach Jianying's native `闪黑` transition with a fixed duration of 500 ms. Never generate or insert a black video/image overlay for this transition.
- Human review happens before the formal draft/export stage. Reviewers may delete or reorder units, correct boundaries and subtitles, replace a verified product visual, or request regeneration. The approved plan is immutable input for the remaining pipeline.
