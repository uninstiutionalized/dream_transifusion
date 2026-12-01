"""Render a self-contained listening page for the paper checkpoint only."""
import base64
import html
from pathlib import Path

import numpy as np
import soundfile as sf


TRACKS = (
    ('clean', '原始 GT', 'Clean reference', '数据集中的原始干净音频', 'REFERENCE'),
    ('noisy', 'Noisy 输入', 'Noisy input', '增强模型接收到的带噪音频', 'INPUT'),
    ('paper_gt', 'Clean GT token 重建', 'Oracle semantic tokens', '干净 S3 token 作为条件 · CFM 8 步', 'ORACLE'),
    ('paper_dream', 'Dream 两步输出', 'Predicted semantic tokens', 'Dream 两步预测 S3 token · CFM 8 步', 'DREAM'),
)
SUBSCORES = (
    ('NISQA_NOISINESS', '噪声'), ('NISQA_DISCONTINUITY', '连续性'),
    ('NISQA_COLORATION', '音色'), ('NISQA_LOUDNESS', '响度'),
)


def waveform_svg(path):
    wave, _ = sf.read(path, dtype='float32', always_2d=True)
    mono = np.max(np.abs(wave), axis=1)
    bars = []
    for index, part in enumerate(np.array_split(mono, 100)):
        peak = float(part.max()) if part.size else 0.0
        height = max(2.0, min(1.0, peak) * 56)
        bars.append(f'<rect x="{index * 6 + 1}" y="{(64-height)/2:.2f}" '
                    f'width="3" height="{height:.2f}" rx="1.5"/>')
    return ('<svg viewBox="0 0 600 64" preserveAspectRatio="none" aria-hidden="true">'
            + ''.join(bars) + '</svg>')


def render_listen_page(examples):
    navigation, sections = [], []
    for index, item in enumerate(examples, 1):
        uid = html.escape(item['id'], quote=True)
        duration = item['files']['clean']['duration']
        gt = item['scores']['paper_gt']['NISQA_MOS']
        dream = item['scores']['paper_dream']['NISQA_MOS']
        delta = dream - gt
        navigation.append(
            f'<a class="sample-link" href="#{uid}"><span class="nav-index">0{index}</span>'
            f'<span><strong>{uid}</strong><small>{duration:.2f} 秒</small></span>'
            f'<span class="nav-delta">Δ {delta:+.3f}<span>NISQA</span></span></a>')
        section = [
            f'<section class="sample" id="{uid}" aria-labelledby="{uid}_title">',
            '<div class="sample-heading"><div class="sample-identity">',
            f'<span class="sample-number">0{index}</span><div><div class="eyebrow">LISTENING SAMPLE</div>',
            f'<h2 id="{uid}_title">{uid}</h2></div></div>',
            f'<div class="sample-meta"><span>{duration:.3f} 秒</span>'
            f'<span>{item["manifests"]["paper_gt"]["num_chunks"]} 个窗口</span></div></div>',
            '<div class="comparison"><div class="transcript"><span class="small-label">参考文本 / GT</span>',
            f'<blockquote>{html.escape(item["reference"])}</blockquote></div>',
            '<div class="score-comparison" aria-label="论文模型 NISQA 对比">',
            f'<div><span class="small-label">GT token 重建</span><strong class="gold">{gt:.3f}</strong></div>',
            '<span class="score-arrow" aria-hidden="true">→</span>',
            f'<div><span class="small-label">Dream 两步</span><strong class="purple">{dream:.3f}</strong></div>',
            f'<span class="score-delta">{delta:+.3f}<small>NISQA 差值</small></span></div></div>',
            '<div class="track-grid">',
        ]
        for key, title, subtitle, description, badge in TRACKS:
            info = item['files'][key]
            path = Path(info['path'])
            mime = 'audio/flac' if path.suffix == '.flac' else 'audio/wav'
            encoded = base64.b64encode(path.read_bytes()).decode('ascii')
            player_id = f'{uid}_{key}'
            score = item['scores'].get(key)
            score_html = (f'<div class="track-score"><span>NISQA</span><strong>{score["NISQA_MOS"]:.3f}</strong></div>'
                          if score else '<span class="source-badge">原始音频</span>')
            section.extend([
                f'<div class="track track-{key}" data-player="{player_id}">',
                '<div class="track-top"><span class="track-badge"><i></i>' + badge + '</span>' + score_html + '</div>',
                f'<h3>{title}</h3><p class="track-subtitle">{subtitle}</p>',
                f'<p class="track-description">{description}</p>',
                '<div class="waveform">' + waveform_svg(path) + '</div>',
                f'<audio controls preload="none" data-group="{uid}" id="{player_id}" '
                f'aria-label="{uid} {title}" src="data:{mime};base64,{encoded}"></audio>',
                f'<div class="track-footer"><span>{info["sample_rate"]/1000:g} kHz · {info["duration"]:.2f}s</span>',
                f'<div><button class="text-button restart" data-target="{player_id}" type="button">↺ 从头播放</button>',
                f'<button class="text-button download" data-target="{player_id}" '
                f'data-filename="{uid}_{key}{path.suffix}" type="button">↓ 下载</button></div></div>',
            ])
            if score:
                section.append('<details class="track-details"><summary>查看 ASR 与 NISQA 子项<span>＋</span></summary>')
                section.append('<span class="small-label">ASR 转写</span><p class="hypothesis">'
                               + html.escape(item['transcripts'][key]['hypothesis']) + '</p>')
                section.append('<div class="subscores">' + ''.join(
                    f'<div><span>{label}</span><strong>{score[field]:.3f}</strong></div>'
                    for field, label in SUBSCORES) + '</div></details>')
            section.append('<p class="play-error" role="status" hidden></p></div>')
        section.append('</div></section>')
        sections.append('\n'.join(section))
    template = (Path(__file__).parent / 'templates/clean_gt_listen.html').read_text()
    return template.replace('{{SAMPLE_NAV}}', '\n'.join(navigation)).replace('{{SAMPLES}}', '\n'.join(sections))
