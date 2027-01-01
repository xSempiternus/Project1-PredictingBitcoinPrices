const $ = (id) => document.getElementById(id);
const pesos = (n) => "$" + String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ".");
const guardar = (k, v) => { try { localStorage.setItem(k, v); } catch { /* sin almacenamiento */ } };
const leer = (k) => { try { return localStorage.getItem(k); } catch { return null; } };
let senal = null;

// Misma regla que repartir() en src/aporte.py.
function repartir(monto, comprar, base) {
  const r = base.map(([d, p]) => [d, d === "Bitcoin" && !comprar ? 0 : Math.floor((monto * p) / 100)]);
  r[0][1] += monto - r.reduce((s, [, v]) => s + v, 0);
  return r;
}

function pintar() {
  const monto = Number($("monto").value.replace(/\D/g, ""));
  const etapa = $("fondo").checked ? "2" : "1";
  $("monto").value = monto ? pesos(monto).slice(1) : "";
  guardar("monto", monto || "");
  guardar("etapa", etapa);
  $("lista").replaceChildren();
  $("vacio").hidden = Boolean(monto && senal);
  if (!monto || !senal) return;
  for (const [destino, v] of repartir(monto, senal.comprar, senal.etapas[etapa])) {
    const li = document.createElement("li");
    const pct = (v / monto) * 100;
    for (const [clase, texto] of [["d", destino], ["v", pesos(v)], ["p", pct.toFixed(1).replace(".", ",") + " %"]]) {
      const s = document.createElement("span");
      s.className = clase;
      s.textContent = texto;
      li.append(s);
    }
    const barra = document.createElement("i");
    barra.style.width = pct + "%";
    li.append(barra);
    $("lista").append(li);
  }
}

function pintarSenal() {
  $("senal").textContent = senal.comprar ? "Comprar Bitcoin" : "No comprar Bitcoin";
  $("senal").className = senal.comprar ? "si" : "no";
  const [a, m, d] = senal.fecha.split("-");
  $("detalle").textContent = `Señal para el ${d}-${m}-${a}. Retorno predicho: ${senal.prediccion.toFixed(2).replace(".", ",")} %. Último cierre: ${pesos(Math.round(senal.ultimo_cierre)).slice(1)} USD.`;
  const dias = Math.round((Date.parse(new Date().toISOString().slice(0, 10)) - Date.parse(senal.fecha)) / 864e5);
  $("atraso").hidden = dias <= 0;
  $("atraso").textContent = `Señal atrasada ${dias} ${dias === 1 ? "día" : "días"}: falta publicar un cierre más reciente.`;
}

async function cargar() {
  try {
    const r = await fetch("senal.json");
    if (!r.ok) throw new Error(r.status);
    senal = await r.json();
    pintarSenal();
  } catch {
    if (!senal) {
      $("senal").textContent = "Sin señal";
      $("detalle").textContent = "No se pudo cargar. Revisa tu conexión y vuelve a abrir la app.";
    }
  }
  pintar();
}

$("monto").value = leer("monto") || "";
$("fondo").checked = leer("etapa") === "2";
$("monto").addEventListener("input", pintar);
$("fondo").addEventListener("change", pintar);
document.addEventListener("visibilitychange", () => { if (!document.hidden) cargar(); });
if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js");
cargar();
