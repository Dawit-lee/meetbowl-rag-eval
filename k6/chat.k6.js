// 챗봇 API 부하 측정. 사용: k6 run -e VUS=5 -e DURATION=60s -e UNIQUE=1 -e OUT=path.json chat.k6.js
import http from 'k6/http';
import { check } from 'k6';
import { SharedArray } from 'k6/data';
import { Counter, Rate, Trend } from 'k6/metrics';

const BE = 'http://localhost:8090/api/v1';
const questions = new SharedArray('questions', () =>
  open('../eval_set_v2.jsonl').split('\n').filter(Boolean).map((line) => JSON.parse(line).question));
const chatDuration = new Trend('chat_duration', true);
const chatFailed = new Rate('chat_failed');
const chatRequests = new Counter('chat_requests');

export const options = {
  vus: Number(__ENV.VUS || 1),
  duration: __ENV.DURATION || '60s',
  summaryTrendStats: ['min', 'med', 'p(90)', 'p(95)', 'max', 'count'],
};

export function setup() {
  const res = http.post(`${BE}/auth/login`, JSON.stringify({ loginId: 'user1', password: '1234' }),
    { headers: { 'Content-Type': 'application/json' } });
  return { token: res.json('data.accessToken') };
}

export default function (data) {
  let question = questions[(__VU * 7919 + __ITER) % questions.length];
  if (__ENV.UNIQUE === '1') question = `${question} (${__VU}-${__ITER}-${Date.now()})`;
  const res = http.post(`${BE}/ai/chat/messages`, JSON.stringify({ question }), {
    headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${data.token}` },
    timeout: '120s',
  });
  chatDuration.add(res.timings.duration);
  chatFailed.add(res.status !== 200);
  chatRequests.add(1);
  check(res, { 'status 200': (r) => r.status === 200 });
}

export function handleSummary(data) {
  const m = data.metrics;
  const out = {
    vus: options.vus, duration: options.duration,
    requests: m.chat_requests.values.count,
    tps: m.chat_requests.values.rate,
    p50_ms: m.chat_duration.values.med, p95_ms: m.chat_duration.values['p(95)'], max_ms: m.chat_duration.values.max,
    error_rate: m.chat_failed.values.rate,
  };
  return { [__ENV.OUT || 'summary.json']: JSON.stringify(out), stdout: JSON.stringify(out) + '\n' };
}
