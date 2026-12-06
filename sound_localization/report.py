from __future__ import annotations

from html import escape
import json
from pathlib import Path

STYLE = """
body{margin:0;background:#101821;color:#e8eff6;font:15px 'Segoe UI','Microsoft YaHei UI',sans-serif}
main{max-width:1160px;margin:auto;padding:32px}h1{font-size:27px;margin-top:0}h2{font-size:18px}
p{line-height:1.8;color:#b5c6d3}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.card,section{background:#192531;border-radius:12px;padding:18px;margin:12px 0}.metric{font:25px Consolas,monospace;color:#55dac5;margin-top:8px}
canvas{width:100%;display:block;background:#131e28;border-radius:8px}#compass{max-width:300px;height:260px;margin:auto}
.plots{display:grid;grid-template-columns:300px 1fr;gap:20px}input[type=range]{width:100%;accent-color:#55dac5}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;border-bottom:1px solid #304250;padding:9px;word-break:break-all}
th{color:#a0b2c2}code{color:#f6c96f}a{color:#55dac5}small{color:#a0b2c2}pre{white-space:pre-wrap;overflow-wrap:anywhere}
@media(max-width:750px){main{padding:16px}.cards{grid-template-columns:1fr 1fr}.plots{grid-template-columns:1fr}}
"""


def _number(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def _document(title, body):
    return f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{escape(title)}</title><style>{STYLE}</style><main>{body}</main></html>'


def write_analysis_report(path: Path, summary: dict, rows: list[dict]):
    stats = summary["statistics"]
    warnings = "".join(f"<p>{escape(w)}</p>" for w in summary["warnings"])
    cards = (("录音时长", f'{summary["duration_seconds"]:.2f} s'),
             ("左右相关系数", _number(stats["lr_correlation"])),
             ("差模保留能量", f'{stats["side_energy_fraction"] * 100:.1f}%' if stats["side_energy_fraction"] is not None else "—"),
             ("已输出方向的窗口", f'{summary["located_fraction"] * 100:.1f}%'))
    card_html = "".join(f'<div class="card"><small>{k}</small><div class="metric">{v}</div></div>' for k, v in cards)
    settings = escape(json.dumps(summary["settings"], ensure_ascii=False))
    model_info = (escape(json.dumps(summary["model"]["angles_deg"], ensure_ascii=False))
                  if summary["model"] and "angles_deg" in summary["model"] else "无标定字典")
    payload = json.dumps(rows, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c").replace("&", "\\u0026")
    body = f"""<h1>录音空间特征与方位分析</h1>
<p>{escape(summary['input'])}<br>{summary['sample_rate']} Hz · 双声道 · 正前 0 / 左 −π/2 / 右 +π/2 / 后 −π</p>
<div class="cards">{card_html}</div><section>{warnings}
<small>差模 S=(L−R)/2，能量以原始左右声道的平均能量为基准；电平下降不等于目标信噪比改善。干扰抑制尚未启用。</small></section>
<section><h2>时间与方向</h2><p>拖动时间轴查看该窗口。候选方向用虚线表示；没有标定模型时不显示方位箭头。曲线断点保留不连续与不确定状态。</p>
<div class="plots"><canvas id="compass"></canvas><div><div id="detail"></div><input id="time" aria-label="选择音频窗口" type="range" min="0" max="{max(len(rows)-1, 0)}" value="0" step="1"><small>交互图最多保留约 4000 个抽样点；全部逐窗数据见 frames.csv。</small></div></div>
<canvas id="levels" style="height:170px"></canvas><canvas id="angles" style="height:170px;margin-top:12px"></canvas></section>
<section><h2>处理信息</h2><p>分析窗 {summary['config']['window_ms']:g} ms，步进 {summary['config']['hop_ms']:g} ms；连续性重置 {summary['boundary_resets']} 次；完整窗口 {summary['feature_frames']} 个。</p>
<p>处理块耗时 P95：{_number(summary['processing_block_ms_p95'])} ms。这里仅计特征提取与匹配，不包含游戏内部、采集等待及屏幕呈现延迟。</p>
<p>状态统计：{escape(json.dumps(summary['status_counts'], ensure_ascii=False))}<br>采集设置：{settings}</p>
<p>标定候选方向 / 度：{model_info}。当前不对候选网格插值。</p>
<small>时间轴使用 WAV 文件偏移秒数。原始流帧号和音频时钟保存在 CSV；上下方向尚未实现。</small></section>
<script type="application/json" id="frames">{payload}</script>
"""
    body += r"""<script>
'use strict';
const rows=JSON.parse(document.getElementById('frames').textContent);
const names={uncalibrated:'未标定',silent:'低于能量门限',invalid_audio:'无效音频',ambiguous:'方向不确定',out_of_model:'不符合标定模型',located:'已定位'};
function context(id){const c=document.getElementById(id),r=c.getBoundingClientRect(),d=window.devicePixelRatio||1;c.width=Math.round(r.width*d);c.height=Math.round(r.height*d);const g=c.getContext('2d');g.scale(d,d);return[g,r.width,r.height]}
function plot(id,fields,min,max,title){const[g,w,h]=context(id);g.font='12px Segoe UI';g.fillStyle='#a0b2c2';g.fillText(title,10,19);const l=55,r=w-15,t=35,b=h-25;g.strokeStyle='#304250';g.fillStyle='#a0b2c2';for(let j=0;j<=4;j++){let y=t+(b-t)*j/4;g.beginPath();g.moveTo(l,y);g.lineTo(r,y);g.stroke();g.fillText((max-(max-min)*j/4).toFixed(0),8,y+4)}if(!rows.length)return;let end=rows[rows.length-1].end_s;for(const[key,color]of fields){g.strokeStyle=color;g.lineWidth=1.3;g.beginPath();let previous=null;for(const a of rows){let v=a[key];if(v===null||v===undefined){previous=null;continue}let x=l+(r-l)*a.start_s/end,y=b-(Math.max(min,Math.min(max,v))-min)/(max-min)*(b-t);if(previous===null||previous.segment!==a.segment||(key==='azimuth_deg'&&Math.abs(v-previous[key])>180))g.moveTo(x,y);else g.lineTo(x,y);previous=a}g.stroke()}g.fillStyle='#a0b2c2';g.fillText('0 s',l,h-7);g.fillText(end.toFixed(2)+' s',r-50,h-7)}
function select(){const i=Number(document.getElementById('time').value),row=rows[i],gwh=context('compass'),g=gwh[0],w=gwh[1],h=gwh[2],cx=w/2,cy=h/2,r=Math.min(w,h)*.34;g.strokeStyle='#405769';g.beginPath();g.arc(cx,cy,r,0,2*Math.PI);g.stroke();g.font='14px Segoe UI';g.fillStyle='#b5c6d3';g.textAlign='center';g.fillText('前 0',cx,cy-r-15);g.fillText('后 ±π',cx,cy+r+23);g.fillText('左 −',cx-r-23,cy+5);g.fillText('右 +',cx+r+23,cy+5);
function arrow(angle,color,dashed){g.strokeStyle=color;g.setLineDash(dashed?[5,4]:[]);g.lineWidth=dashed?1.5:3;g.beginPath();g.moveTo(cx,cy);g.lineTo(cx+Math.sin(angle)*r*.9,cy-Math.cos(angle)*r*.9);g.stroke();g.setLineDash([])}
if(!row){document.getElementById('detail').textContent='没有完整分析窗口';return}
if(row.azimuth_rad!==null)arrow(row.azimuth_rad,'#55dac5',false);else for(const candidate of row.candidates||[])arrow(candidate.azimuth_rad,'#f6c96f',true);
document.getElementById('detail').textContent=`${row.start_s.toFixed(3)}–${row.end_s.toFixed(3)} s · ${names[row.status]||row.status} | 方位 ${row.azimuth_deg===null?'—':row.azimuth_deg.toFixed(2)+'°'} | ILD ${row.ild_r_minus_l_db.toFixed(2)} dB | L 相对 R 延时 ${row.gcc_delay_us===null?'—':row.gcc_delay_us.toFixed(1)+' μs'} | 匹配间隔分数 ${row.confidence_score===null?'—':row.confidence_score.toFixed(3)}（非概率）`;
}
function draw(){plot('levels',[['rms_l_dbfs','#55dac5'],['rms_r_dbfs','#f6c96f']],-90,0,'左右电平 / dBFS');plot('angles',[['azimuth_deg','#55dac5']],-180,180,'已输出的水平方位 / 度');select()}
document.getElementById('time').addEventListener('input',select);window.addEventListener('resize',draw);draw();
</script>"""
    path.write_text(_document("录音方位分析", body), encoding="utf-8")


def write_evaluation_report(path: Path, metrics: dict, rows: list[dict]):
    summary = "".join(f"<tr><th>{escape(k)}</th><td>{escape(str(v))}</td></tr>"
                      for k, v in metrics.items() if k not in {"notes", "schema_version"})
    columns = ("manifest_row", "event_type", "truth_deg", "prediction_deg", "error_deg", "status", "accepted_windows")
    header = "".join(f"<th>{escape(k)}</th>" for k in columns)
    table = "".join("<tr>" + "".join(f"<td>{escape(str(row[k]))}</td>" for k in columns) + "</tr>" for row in rows)
    notes = "".join(f"<p>{escape(n)}</p>" for n in metrics["notes"])
    path.write_text(_document("方位模型独立测试评估", f"<h1>方位模型独立测试评估</h1><section>{notes}</section><section><table>{summary}</table></section><section><h2>事件结果</h2><table><tr>{header}</tr>{table}</table></section>"), encoding="utf-8")
