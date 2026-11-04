import { useEffect, useState } from 'react';
import { BookOpen, Brain, CheckCircle2, Dumbbell, Loader2, TrendingUp } from 'lucide-react';
import { api, post } from '../api';
import { day, hm, pct } from '../format';

interface ModelInfo { mode: string; version?: string; last_full_training_ist?: string; last_refit_ist?: string; age_days?: number; training_due?: boolean; missing?: boolean }
interface Status {
  models: ModelInfo[]; running: { id: string; kind: string; message: string; started_at_ist: string }[];
  last_learning: { at_ist: string; action: string; graded: number } | null; max_age_days: number;
}

interface Improvement {
  lessons: { date: string; you_said: string; what_changed: string }[];
  models: { version: string; mode: string; trained_at_ist: string; active: boolean;
    live: { days: number; first_day: string; last_day: string; hit_rate: number; top10_vs_avg_pct: number } | null }[];
}

const when = (iso?: string) => (iso ? `${day(iso.slice(0, 10))}, ${hm(iso)}` : '—');

/** Two buttons for the two maintenance jobs, with plain explanations and live status. */
export default function SystemPage() {
  const [s, setS] = useState<Status | null>(null);
  const [msg, setMsg] = useState('');
  const [imp, setImp] = useState<Improvement | null>(null);
  const load = () => api<Status>('/api/system/status').then(setS).catch((e) => setMsg(e.message));
  useEffect(() => { api<Improvement>('/api/system/improvement').then(setImp).catch(() => {}); }, []);
  useEffect(() => { load(); const t = setInterval(load, 10000); return () => clearInterval(t); }, []);

  async function start(kind: 'train' | 'learn') {
    setMsg('');
    try {
      const job = await post(kind === 'train' ? '/api/model/train' : '/api/model/learn');
      setMsg(job.kind !== kind ? `Another job is already running (${job.kind}). Wait for it to finish.` :
        `Started. It runs in the background; you can keep using the app. Progress shows in the blue bar at the top.`);
      load();
    } catch (e: any) { setMsg(e.message); }
  }

  const running = s?.running.find((j) => j.kind === 'train' || j.kind === 'learn');
  const due = s?.models.some((m) => m.training_due || m.missing);
  const pre = s?.models.find((m) => m.mode === 'preopen');
  return (
    <section className="home">
      <div className="hero"><div>
        <h2>System: train and learn</h2>
        <p>Two jobs keep the forecasts up to date. Both run automatically when the app is open at the right time, but you can
          start them here yourself.</p>
      </div></div>
      {msg && <div className="notice info">{msg}</div>}
      {running && <div className="workBar"><Loader2 size={15} className="spin" /> <b>Running: {running.kind === 'train' ? 'Weekly training' : 'Learning'}</b>
        {' '}· {running.message} <small>(started {hm(running.started_at_ist)})</small></div>}

      <div className="twoCol">
        <div className="panel sysCard">
          <h3><Dumbbell size={20} /> Weekly training</h3>
          <p>Re-tests the models on the last 2 years and builds new ones from all data. Do it <b>once a week, on a Saturday or
            Sunday</b>. Takes about <b>45 minutes</b>.</p>
          <p className="small">Last full training: <b>{when(pre?.last_full_training_ist)}</b>
            {pre?.age_days != null && <> ({pre.age_days} days ago)</>}<br />
            {due ? <b className="down">Training is due now (older than {s?.max_age_days} days).</b>
              : <span className="up"><CheckCircle2 size={13} /> Up to date.</span>}</p>
          <button className="big" disabled={!!running} onClick={() => start('train')}>
            <Dumbbell size={17} />{running?.kind === 'train' ? 'Training…' : 'Train now'}</button>
          <small className="muted">Avoid starting it between 8:30 and 9:30 am: it would delay the morning report.</small>
        </div>

        <div className="panel sysCard">
          <h3><Brain size={20} /> Learn from today</h3>
          <p>Checks today's forecasts against the real closing prices, notes what went wrong, and updates the models with today's
            data. Runs by itself at <b>7 pm</b> if the app is open; press this if you close the app earlier. Takes about <b>15–20 minutes</b>.</p>
          <p className="small">Last learning: <b>{when(s?.last_learning?.at_ist)}</b>
            {s?.last_learning && <> · {s.last_learning.graded} report(s) graded</>}</p>
          <button className="big" disabled={!!running} onClick={() => start('learn')}>
            <Brain size={17} />{running?.kind === 'learn' ? 'Learning…' : 'Learn now'}</button>
          <small className="muted">Best after 4 pm, when today's closing prices are final.</small>
        </div>
      </div>

      {imp && (
        <div className="panel">
          <h3><TrendingUp size={20} /> Model improvement: how each version did in the real market</h3>
          <p className="small">Every time the model learns, a new version is made. "Right" = % of shares where the up/down call was
            correct (50% = coin toss). "Top 10 vs average" = how the model's top 10 did compared with all shares that day.
            {' '}<b>A few days is too little to judge</b>; look at 20+ days.</p>
          <div className="tableWrap"><table>
            <thead><tr><th>Made on</th><th>Type</th><th>Used on (real days)</th><th>Right</th><th>Top 10 vs average</th><th></th></tr></thead>
            <tbody>{[...imp.models].reverse().map((m) => (
              <tr key={m.version}>
                <td>{when(m.trained_at_ist)}</td><td>{m.mode === 'preopen' ? 'Before 9:15' : 'After open'}</td>
                <td>{m.live ? `${m.live.days} day(s), ${day(m.live.first_day)}${m.live.days > 1 ? ` – ${day(m.live.last_day)}` : ''}` : 'not graded yet'}</td>
                <td>{m.live ? <b className={m.live.hit_rate >= 0.5 ? 'up' : 'down'}>{Math.round(m.live.hit_rate * 100)}%</b> : '—'}</td>
                <td>{m.live ? <b className={m.live.top10_vs_avg_pct >= 0 ? 'up' : 'down'}>{pct(m.live.top10_vs_avg_pct)}</b> : '—'}</td>
                <td>{m.active && <span className="tag">in use now</span>}</td>
              </tr>))}</tbody>
          </table></div>
        </div>)}

      {imp && (
        <div className="panel">
          <h3><BookOpen size={20} /> What you taught (and what was changed)</h3>
          <p className="small">Every instruction you give is saved here with the date and the change made, so nothing is forgotten.</p>
          <div className="tableWrap"><table>
            <thead><tr><th>Date</th><th>You said</th><th>What was changed</th></tr></thead>
            <tbody>{[...imp.lessons].reverse().map((l, i) => (
              <tr key={i}><td>{day(l.date)}</td><td>{l.you_said}</td><td>{l.what_changed}</td></tr>))}</tbody>
          </table></div>
        </div>)}
    </section>
  );
}
