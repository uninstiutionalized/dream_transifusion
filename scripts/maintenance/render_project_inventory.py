#!/usr/bin/env python3
"""Render audited inventory JSON as searchable configuration/result tables.

This is a reporting operation; it never mutates training or inference outputs.
"""
import csv
import io
import json
import os
from pathlib import Path
from collections import defaultdict

from project_inventory import ROOT, OUT


def read(name):
    return json.loads((OUT/name).read_text())


def rel(path):
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)


def escape(value):
    return str(value).replace('|', '\\|').replace('\n', ' ')


def link(path, label=None):
    path=Path(path)
    label=escape(label if label is not None else rel(path))
    if not path.exists():
        return f'`{label}`（已删除/不存在）'
    return f'[{label}](<{os.path.relpath(path,OUT)}>)'


def emit(name, lines):
    (OUT/name).write_text('\n'.join(lines)+'\n')


def table(headers, rows):
    return ['| '+' | '.join(headers)+' |', '| '+' | '.join('---' for _ in headers)+' |']+[
        '| '+' | '.join(escape(x) for x in row)+' |' for row in rows]


def flatten_fields(value, prefix=''):
    if isinstance(value,dict):
        for key,item in value.items():
            yield from flatten_fields(item,f'{prefix}.{key}' if prefix else key)
    elif isinstance(value,list):
        for index,item in enumerate(value):yield from flatten_fields(item,f'{prefix}[{index}]')
    else:
        yield prefix,value


def config_summary(config):
    if not isinstance(config,dict):return '非模型配置'
    parts=[]
    for k in ('semantic_architecture','semantic_mode','semantic_fm_grad','cfm_depth','depth','dim','text_dim','cfm_text_dim'):
        if k in config.get('model',{}):parts.append(f'{k}={config["model"][k]}')
    for k,v in config.get('batch',{}).items():
        if k in ('frames_per_rank','max_seconds','max_samples'):parts.append(f'{k}={v}')
    for k in ('audio_backend','model_type','architecture'):
        if k in config:parts.append(f'{k}={config[k]}')
    return '; '.join(parts) or '数据/公共/旧入口；完整字段见JSON'


def render_configs(inv):
    rows=[]
    for item in inv['configs']:
        cfg=item.get('resolved',{})
        state='仅静态解析；本次未运行模型'
        if item.get('validation_error') or item.get('error'):state='加载失败：'+str(item.get('validation_error') or item.get('error'))
        elif item.get('resolution','').startswith('actual'):state='当前加载器通过（不等于模型执行测试）'
        if any(x in item['path'] for x in ('/backup/','/archive/')):state='历史归档；'+state
        if any(x in Path(item['path']).name for x in ('smoke','debug')):state='调试配置；输出状态见清理表'
        if 'native_latent_cfm_cfm_only' in item['path']:state='实验已取消；仍为joint继承依赖'
        if '/qwen' in item['path']:state='历史Qwen/公共继承基底，未删除'
        chain=' → '.join(Path(p).name for p in item.get('inheritance_chain',[]))
        rows.append([link(item['path']),item.get('family','未知'),state,chain,config_summary(cfg)])
    emit('CONFIG_INDEX.md',[
        '# 当前配置索引', '', f'快照：{inv["timestamp"]}；{len(rows)}个YAML。不是{len(rows)}种模型。',
        '', '所有 extends 已递归展开；Transfusion目录模型配置另外调用实际 load_config（含默认值和校验）。其他入口只合并显式继承，不推测隐式默认值。',
        '历史运行参数应查看结果目录保存的 config/runtime，不能用今天的 YAML 改写历史。',
        '', 'Dream Transfusion的25个专用配置已删除；原始扫描保存在 [inventory.json](inventory.json)，删除清单见 [retired_dream_transfusion.json](retired_dream_transfusion.json)。',
        '',*table(['配置','类别','状态','继承链（父→子）','结构/数据形状字段'],rows),
        '', '完整当前解析结果：[inventory_after.json](inventory_after.json)。模型解释与数据规则见 [模型/数据目录](../../docs/MODEL_AND_DATA_CATALOG_20261130.md)。'])


def combined_metrics(inv):
    by={m['directory']:m for m in inv['metrics']}; merged={}
    for path,m in by.items():
        parent=str(Path(path).parent)
        dest=parent if set(m['scores']).issubset({'CAcc','WER','CER'}) and parent in by else path
        row=merged.setdefault(dest,{'directory':dest,'scores':{},'files':{},'sample_counts':{},'csv_unique_ids':{}})
        for k in ('scores','files','sample_counts','csv_unique_ids'):row[k].update(m[k])
    return list(merged.values())


def dataset(path):
    p=path.lower()
    if 'streaming_100ms' in p:return 'URGENT/100ms流式或流式诊断'
    if 'train500' in p:return 'train500（同分布诊断）'
    if 'codeswitch' in p:return 'codeswitch'
    if 'aatc' in p:return 'AATC2025'
    if 'dns_' in p or '/dns/' in p:return 'DNS'
    if 'urgent' in p:return 'URGENT2026（样本数见列）'
    return '其他/需查看原manifest'


def metric_note(path):
    p=path.lower()
    notes=[]
    if 'timuse_paper_ft9k_clean_s3_20261129' in p:notes.append('旧GT幅度路径，已被raw_gain替代')
    elif 'aligned10s_gt_s3_60k' in p:notes.append('旧GT token；另有fresh-token重测')
    if any(s in p for s in ('clean_gt','gt_s3','gt_longcat','clean_s3','longcat_gt')):notes.append('clean oracle条件')
    if any(s in p for s in ('random','shuffle')):notes.append('条件消融')
    if 'rate_matched' in p:notes.append('4卡60k，半训练预算')
    if 'transfusion_dream7b_60k' in p:notes.append('历史；用户已要求删除生成音频，保留指标')
    if any(s in p for s in ('normpeak','_rerun','probe','audit','smoke','codec_reconstruction')):notes.append('诊断/历史变体；查看原记录')
    return '; '.join(notes) or '以原实验配置为准'


def render_metrics(inv):
    merged=combined_metrics(inv); keys=['SIG','BAK','OVRL','P808','UTMOS','NISQA_MOS','CAcc','WER','CER']
    rows=[]; csv_rows=[]
    for m in sorted(merged,key=lambda x:(dataset(x['directory']),x['directory'])):
        scores=m['scores']; counts=m['sample_counts']
        q='/'.join(str(counts.get(x,'?')) for x in ('_dnsmos.json','_utmos.json','_nisqa.json'))
        values=[f'{scores[k]:.{4 if k in ("CAcc","WER","CER") else 3}f}' if isinstance(scores.get(k),(int,float)) else '' for k in keys]
        rows.append([link(m['directory']),dataset(m['directory']),q,counts.get('ASR','—'),*values,metric_note(m['directory'])])
        csv_rows.append({'directory':m['directory'],'dataset':dataset(m['directory']), 'quality_counts_DNS_UTMOS_NISQA':q,
            'ASR_count':counts.get('ASR',''), **{k:scores.get(k,'') for k in keys},'notes':metric_note(m['directory'])})
    emit('METRICS.md',['# 已有质量与ASR结果索引','',f'快照：{inv["timestamp"]}；合并同一eval目录下的质量/ASR文件，得到{len(rows)}组记录。',
        '', '这里列出找到的原始均值，不重新评测。质量计数按DNSMOS/UTMOS/NISQA顺序；ASR计数取num_utterances。空白表示没有找到相应分数，不能当成零。',
        '完整覆盖、音频仍存在与推理参数一致是不同条件。1023条计数不证明不同运行的样本ID、chunk、增益或CFG一致；请结合主索引与原实验记录比较。',
        '各项原始JSON/CSV绝对路径、CSV行数及唯一ID数量保存在 [metrics_index.json](metrics_index.json)。历史ASR的CAcc定义应以原文件为准；当前URGENT口径为1−CER。',
        '',*table(['eval目录','数据集/模式','质量条数 D/U/N','ASR条数',*keys,'说明'],rows)])
    (OUT/'metrics_index.json').write_text(json.dumps(merged,ensure_ascii=False,indent=2)+'\n')
    with (OUT/'metrics_index.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
    return merged


def render_directories(inv):
    rows=[]; kinds={'temporary_candidate':'临时名命中（保留理由见清理表）','training_or_history':'训练/历史',
        'correctness_evidence':'正确性证据','analysis_or_evidence':'分析/试听/可视化','data_index_or_manifest':'数据索引',
        'inference_or_evaluation':'推理/评测','other_or_group':'分组/其他'}
    audio=inv.get('audio_directories',[])
    for d in inv['directories']:
        # Keep listing of results compact; exclude library-internal debug modules.
        if '/python_deps/' in d['path']:continue
        logs=[(p,v) for p,v in inv['latest_log_rows'].items() if p.startswith(d['path']+'/')]
        log_updates=[v.get('update',v.get('step')) for _,v in logs]
        log_updates=[v for v in log_updates if isinstance(v,(int,float))]
        ap=[a for a in audio if a['path']==d['path'] or a['path'].startswith(d['path']+'/')]
        audio_count=sum(a['count'] for a in ap)
        meta='; '.join(link(p,Path(p).parent.name+'/'+Path(p).name) for p in d['metadata_paths'][:6]) or '未扫描到'
        rows.append([link(d['path']),kinds.get(d['kind'],d['kind']),d['latest_checkpoint_update'] or '未发现编号权重',
            max(log_updates) if log_updates else '—',f'{audio_count}（{len(ap)}目录）' if ap else '未扫描到',len(d['metric_directories']),meta])
    emit('RESULT_DIRECTORIES.md',['# 保留的结果目录索引','',f'清理后快照：{inv["timestamp"]}。',
        '', '覆盖主runs和gse_baseline/runs的一级目录、外部模型子目录及流式运行组。目录类别为辅助分类；精确作用见主总览和原实验记录。',
        '“编号权重”只按现存文件名扫描，不加载checkpoint；非编号model_last不用于猜测步数。日志最大update不保证已保存该步。',
        '音频数包含子目录、分片及链接，也可能包含输入/副本，**不是唯一推理样本数或完成率**。不跟随目录软链接，不遍历source/wandb等源码或日志媒体树。',
        '',*table(['目录','用途','编号checkpoint最大步','日志最大步','音频目录项数（含链接）','原始指标目录数','保存配置/元信息'],rows),
        '', '全部checkpoint绝对路径、大小和元信息在 [inventory_after.json](inventory_after.json)。各项指标见 [METRICS.md](METRICS.md)。'])


def render_cleanup():
    plan=read('cleanup_plan.json'); result=read('cleanup_result.json'); outcomes={r['path']:r for r in result['records']}
    deleted=[r for r in result['records'] if r['status']=='deleted']
    rows=[]
    for record in plan['records']:
        outcome=outcomes.get(record['path'],{})
        rows.append([record['relative'],outcome.get('status',record['action']),
            f'{record["footprint"]["allocated_bytes"]/2**30:.4f}',record['footprint']['files'],outcome.get('reason',record['reason']),
            link(outcome['summary'],'摘要') if outcome.get('summary') else '—'])
    total=sum(r['allocated_bytes'] for r in deleted)
    emit('CLEANUP.md',['# 临时输出清理记录（2026-11-30）','',
        f'已删除{len(deleted)}个独立目录根；文件条目{sum(r["files"] for r in deleted):,}个；删除前stat分配块合计{total:,} bytes（{total/2**30:.2f} GiB）。',
        '此为被删除文件的stat分配块统计；硬链接、共享文件系统计费和快照可能影响实际释放空间，不把它当作磁盘free-space差值。',
        '', '用户授权清理闲置smoke/debug/benchmark/profiler输出。删除前检查本地进程、VC状态、保存输入依赖、软链接、完整评测和非临时checkpoint；按明确路径操作且不跟随软链接。',
        '保留最初RE-USE CPU/NPU波形、流式正确性profile和正式实验依赖库。正式训练、数据索引、1023条评测、train500、试听页、TensorBoard和正在运行的流式任务保留。',
        '',*table(['原目录','结果','原分配量/GiB','普通文件条目数','原因','小型摘要'],rows),
        '', '原始审计：[cleanup_plan.json](cleanup_plan.json)；执行结果：[cleanup_result.json](cleanup_result.json)。',
        '另按用户后续指令删除Dream Transfusion的25个YAML和1个专用启动脚本；这些不计入上述结果目录数量。详见 [删除登记](retired_dream_transfusion.json)。'])


def main():
    inv=read('inventory_after.json')
    render_configs(inv);render_directories(inv);render_metrics(inv);render_cleanup()
    print('Rendered configuration, directory, metric and cleanup indices.')


if __name__=='__main__':main()
