/**
 * script.js — Delivery Delay Predictor frontend logic.
 * Populates the state/category dropdowns, wires the form to the FastAPI
 * /predict endpoint, and renders the result (verdict, probability bar,
 * top reasons).
 */

// When FastAPI serves this frontend, use its own origin. GitHub Pages is a
// static host, so point it at a separately deployed API with either
// `?api=https://your-api.example.com` or `window.DELAY_API_BASE`.
const configuredApiBase = new URLSearchParams(window.location.search).get("api")
  || window.DELAY_API_BASE;
const API_BASE = configuredApiBase
  ? configuredApiBase.replace(/\/$/, "")
  : (window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1")
    ? window.location.origin
    : "";

// Real Brazilian state codes present in the Olist dataset.
const STATES = [
  "AC", "AL", "AM", "AP", "BA", "CE", "DF", "ES", "GO", "MA", "MG", "MS",
  "MT", "PA", "PB", "PE", "PI", "PR", "RJ", "RN", "RO", "RR", "RS", "SC",
  "SE", "SP", "TO",
];

// Real product categories present in the Olist dataset (English names).
const CATEGORIES = [
  "agro_industry_and_commerce", "air_conditioning", "art", "arts_and_craftmanship",
  "audio", "auto", "baby", "bed_bath_table", "books_general_interest",
  "books_imported", "books_technical", "cds_dvds_musicals", "christmas_supplies",
  "cine_photo", "computers", "computers_accessories", "consoles_games",
  "construction_tools_construction", "construction_tools_lights",
  "construction_tools_safety", "cool_stuff", "costruction_tools_garden",
  "costruction_tools_tools", "diapers_and_hygiene", "drinks", "dvds_blu_ray",
  "electronics", "fashio_female_clothing", "fashion_bags_accessories",
  "fashion_childrens_clothes", "fashion_male_clothing", "fashion_shoes",
  "fashion_sport", "fashion_underwear_beach", "fixed_telephony", "flowers",
  "food", "food_drink", "furniture_bedroom", "furniture_decor",
  "furniture_living_room", "furniture_mattress_and_upholstery", "garden_tools",
  "health_beauty", "home_appliances", "home_appliances_2", "home_comfort_2",
  "home_confort", "home_construction", "housewares",
  "industry_commerce_and_business", "kitchen_dining_laundry_garden_furniture",
  "la_cuisine", "luggage_accessories", "market_place", "music",
  "musical_instruments", "office_furniture", "party_supplies", "perfumery",
  "pet_shop", "security_and_services", "signaling_and_security",
  "small_appliances", "small_appliances_home_oven_and_coffee", "sports_leisure",
  "stationery", "tablets_printing_image", "telephony", "toys", "watches_gifts",
];

function populateSelect(id, values, defaultValue) {
  const select = document.getElementById(id);
  select.innerHTML = "";
  for (const v of values) {
    const opt = document.createElement("option");
    opt.value = v;
    opt.textContent = v;
    if (v === defaultValue) opt.selected = true;
    select.appendChild(opt);
  }
}

function initForm() {
  populateSelect("seller_state", STATES, "SP");
  populateSelect("customer_state", STATES, "RJ");
  populateSelect("product_category", CATEGORIES, "furniture_decor");

  const hourSlider = document.getElementById("order_hour");
  const hourDisplay = document.getElementById("order_hour_display");
  hourSlider.addEventListener("input", () => {
    hourDisplay.textContent = hourSlider.value;
  });
}

async function checkHealth() {
  const dot = document.getElementById("api-status");
  const text = document.getElementById("api-status-text");
  if (!API_BASE) {
    dot.className = "status-dot status-unknown";
    text.textContent = "API not configured — add ?api=https://your-api-url";
    return;
  }
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) throw new Error("bad status");
    const data = await res.json();
    dot.className = "status-dot status-ok";
    text.textContent = `API online · ${data.model}`;
  } catch (err) {
    dot.className = "status-dot status-down";
    text.textContent = "API unreachable — start it with uvicorn";
  }
}

function readForm() {
  return {
    seller_state: document.getElementById("seller_state").value,
    customer_state: document.getElementById("customer_state").value,
    product_category: document.getElementById("product_category").value,
    product_weight_g: parseFloat(document.getElementById("product_weight_g").value),
    freight_value: parseFloat(document.getElementById("freight_value").value),
    estimated_delivery_days: parseInt(document.getElementById("estimated_delivery_days").value, 10),
    items_count: parseInt(document.getElementById("items_count").value, 10),
    order_hour: parseInt(document.getElementById("order_hour").value, 10),
    seller_delay_rate: parseFloat(document.getElementById("seller_delay_rate").value) / 100,
  };
}

function renderResult(data) {
  const resultSection = document.getElementById("result");
  const verdict = document.querySelector(".result-verdict");
  const icon = document.getElementById("result-icon");
  const label = document.getElementById("result-label");
  const probValue = document.getElementById("probability-value");
  const probFill = document.getElementById("probability-fill");
  const reasonsList = document.getElementById("reasons-list");

  resultSection.classList.remove("hidden");
  document.getElementById("error").classList.add("hidden");

  const pct = Math.round(data.probability * 100);

  if (data.will_be_late) {
    verdict.className = "result-verdict late";
    icon.textContent = "❌";
    label.textContent = "WILL BE LATE";
  } else {
    verdict.className = "result-verdict on-time";
    icon.textContent = "✅";
    label.textContent = "ON TIME";
  }

  probValue.textContent = `${pct}%`;
  probFill.style.width = `${pct}%`;

  reasonsList.innerHTML = "";
  const reasons = (data.top_reasons || []).slice(0, 3);
  for (const reason of reasons) {
    const li = document.createElement("li");
    li.textContent = reason;
    reasonsList.appendChild(li);
  }
}

function renderError(message) {
  const errorBox = document.getElementById("error");
  errorBox.textContent = `Prediction failed: ${message}`;
  errorBox.classList.remove("hidden");
  document.getElementById("result").classList.add("hidden");
}

async function handleSubmit(event) {
  event.preventDefault();
  const submitBtn = document.getElementById("submit-btn");
  submitBtn.disabled = true;
  submitBtn.textContent = "Predicting…";

  try {
    if (!API_BASE) {
      throw new Error("Prediction API is not configured. Add ?api=https://your-api-url to this page URL.");
    }
    const payload = readForm();
    const res = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `HTTP ${res.status}`);
    }

    const data = await res.json();
    renderResult(data);
  } catch (err) {
    renderError(err.message);
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Predict Delivery Risk";
  }
}

document.addEventListener("DOMContentLoaded", () => {
  initForm();
  checkHealth();
  document.getElementById("predict-form").addEventListener("submit", handleSubmit);
});
