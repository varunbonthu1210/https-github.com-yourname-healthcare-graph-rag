/**
 * k6 Load Test — Healthcare Graph RAG Platform
 * Tests: clinical queries, drug interactions, billing validation, prior auth
 *
 * Run:
 *   k6 run load_tests/k6_script.js
 *   k6 run --vus 100 --duration 5m load_tests/k6_script.js
 *   k6 run --stage "0:0,2m:50,5m:200,7m:200,10m:0" load_tests/k6_script.js
 */

import http from "k6/http";
import { check, sleep } from "k6";
import { Counter, Rate, Trend } from "k6/metrics";

const BASE_URL = __ENV.BASE_URL || "http://localhost:8000";
const API_KEY = __ENV.API_KEY || "test-api-key";

// Custom metrics
const drugInteractionErrors = new Counter("drug_interaction_errors");
const billingValidationErrors = new Counter("billing_validation_errors");
const graphRagLatency = new Trend("graph_rag_latency_ms");
const cacheHitRate = new Rate("cache_hit_rate");
const p99SLO = new Rate("p99_slo_met"); // SLO: p99 < 5s

// Test configuration
export const options = {
  stages: [
    { duration: "1m", target: 10 },   // Warm-up
    { duration: "3m", target: 50 },   // Ramp-up
    { duration: "5m", target: 100 },  // Sustained load
    { duration: "2m", target: 200 },  // Stress test
    { duration: "2m", target: 50 },   // Scale down
    { duration: "1m", target: 0 },    // Cool-down
  ],
  thresholds: {
    // P99 latency SLO: clinical queries < 5s
    "http_req_duration{endpoint:clinical_query}": ["p(99)<5000"],
    // P99 latency SLO: drug interaction < 2s
    "http_req_duration{endpoint:drug_interaction}": ["p(99)<2000"],
    // Error rate < 1%
    http_req_failed: ["rate<0.01"],
    // Cache hit rate > 20% under load
    cache_hit_rate: ["rate>0.20"],
  },
};

const CLINICAL_QUERIES = [
  "What are the drug interactions between warfarin and aspirin?",
  "Is prior authorization required for total knee arthroplasty under Medicare?",
  "Can a patient with chronic kidney disease take metformin?",
  "What ICD-10 code should be used for atrial fibrillation with RVR?",
  "What are the contraindications for simvastatin with amiodarone?",
  "What documentation is required for CPT 27447 prior authorization?",
];

const DRUG_LISTS = [
  ["warfarin", "aspirin"],
  ["simvastatin", "amiodarone"],
  ["warfarin", "amiodarone", "aspirin"],
  ["lisinopril", "metformin"],
  ["clopidogrel", "aspirin"],
];

const BILLING_SCENARIOS = [
  { icd10: "M17.11", cpt_codes: ["27447"], payer: "CMS" },
  { icd10: "I48.0", cpt_codes: ["93306", "93000"], payer: "CMS" },
  { icd10: "E11.9", cpt_codes: ["99213"], payer: "Aetna" },
];

const headers = {
  "Content-Type": "application/json",
  "X-User-ID": "load-test-user",
};

export default function () {
  // Distribute load across endpoints
  const rand = Math.random();

  if (rand < 0.4) {
    testClinicalQuery();
  } else if (rand < 0.7) {
    testDrugInteraction();
  } else if (rand < 0.85) {
    testBillingValidation();
  } else if (rand < 0.95) {
    testPriorAuth();
  } else {
    testHealthCheck();
  }

  sleep(0.1 + Math.random() * 0.5); // 100-600ms think time
}

function testClinicalQuery() {
  const query = CLINICAL_QUERIES[Math.floor(Math.random() * CLINICAL_QUERIES.length)];
  const payload = JSON.stringify({
    query,
    max_hops: 4,
    user_id: "load-test",
  });

  const start = Date.now();
  const response = http.post(`${BASE_URL}/api/v1/clinical/query`, payload, {
    headers,
    tags: { endpoint: "clinical_query" },
  });
  const latency = Date.now() - start;

  graphRagLatency.add(latency);
  p99SLO.add(latency < 5000);

  const ok = check(response, {
    "clinical query status 200": (r) => r.status === 200,
    "has response field": (r) => JSON.parse(r.body).response !== undefined,
    "has intent field": (r) => JSON.parse(r.body).intent !== undefined,
  });

  if (!ok && response.status !== 200) {
    console.error(`Clinical query failed: ${response.status} - ${response.body.substring(0, 200)}`);
  }

  // Track cache hits
  try {
    const body = JSON.parse(response.body);
    cacheHitRate.add(body.cache_hit === true);
  } catch {}
}

function testDrugInteraction() {
  const medications = DRUG_LISTS[Math.floor(Math.random() * DRUG_LISTS.length)];
  const payload = JSON.stringify({ medications, patient_id: "LOAD_TEST" });

  const response = http.post(
    `${BASE_URL}/api/v1/clinical/drug-interaction`,
    payload,
    { headers, tags: { endpoint: "drug_interaction" } }
  );

  const ok = check(response, {
    "drug interaction status 200": (r) => r.status === 200,
    "has risk_score": (r) => JSON.parse(r.body).risk_score !== undefined,
    "has interactions array": (r) => Array.isArray(JSON.parse(r.body).interactions),
  });

  if (!ok) drugInteractionErrors.add(1);
}

function testBillingValidation() {
  const scenario = BILLING_SCENARIOS[Math.floor(Math.random() * BILLING_SCENARIOS.length)];
  const payload = JSON.stringify(scenario);

  const response = http.post(
    `${BASE_URL}/api/v1/compliance/billing/validate`,
    payload,
    { headers, tags: { endpoint: "billing_validate" } }
  );

  const ok = check(response, {
    "billing validate status 200": (r) => r.status === 200,
    "has validations array": (r) => Array.isArray(JSON.parse(r.body).validations),
  });

  if (!ok) billingValidationErrors.add(1);
}

function testPriorAuth() {
  const payload = JSON.stringify({
    procedure_cpt: "27447",
    diagnosis_icd10: "M17.11",
    payer: "CMS",
  });

  const response = http.post(
    `${BASE_URL}/api/v1/compliance/prior-auth`,
    payload,
    { headers, tags: { endpoint: "prior_auth" } }
  );

  check(response, {
    "prior auth status 200": (r) => r.status === 200,
    "has required field": (r) => JSON.parse(r.body).required !== undefined,
    "has turnaround_days": (r) => JSON.parse(r.body).turnaround_days !== undefined,
  });
}

function testHealthCheck() {
  const response = http.get(`${BASE_URL}/api/v1/health`, {
    tags: { endpoint: "health" },
  });
  check(response, {
    "health check 200": (r) => r.status === 200,
    "status healthy": (r) => JSON.parse(r.body).status === "healthy",
  });
}

export function handleSummary(data) {
  return {
    "load_tests/results/k6_summary.json": JSON.stringify(data, null, 2),
    stdout: textSummary(data, { indent: " ", enableColors: true }),
  };
}

function textSummary(data, options) {
  const metrics = data.metrics;
  return `
Healthcare Graph RAG — Load Test Summary
=========================================
Total Requests:    ${metrics.http_reqs?.values?.count || 0}
Failed Requests:   ${metrics.http_req_failed?.values?.passes || 0}
Error Rate:        ${((metrics.http_req_failed?.values?.rate || 0) * 100).toFixed(2)}%

Latency (all endpoints):
  P50:  ${metrics.http_req_duration?.values?.["p(50)"]?.toFixed(0) || "N/A"}ms
  P95:  ${metrics.http_req_duration?.values?.["p(95)"]?.toFixed(0) || "N/A"}ms
  P99:  ${metrics.http_req_duration?.values?.["p(99)"]?.toFixed(0) || "N/A"}ms

Clinical Query Latency:
  P99:  ${data.metrics["http_req_duration{endpoint:clinical_query}"]?.values?.["p(99)"]?.toFixed(0) || "N/A"}ms (SLO: <5000ms)

Cache Hit Rate:    ${((metrics.cache_hit_rate?.values?.rate || 0) * 100).toFixed(1)}%
SLO Met (p99<5s): ${((metrics.p99_slo_met?.values?.rate || 0) * 100).toFixed(1)}%
`;
}
