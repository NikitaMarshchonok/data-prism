// The exported report runs the same calculator offline. Ratios stay exact until
// the final cent, including half-cent ties (round to even as on the server).
(() => {
    "use strict";
    const limit = 2n ** 52n;
    const multiply = ([a, b], [c, d]) => [a * c, b * d];
    const decimal = text => {
        const match = /^(-?\d{1,12})(?:\.(\d{1,4}))?$/.exec(text);
        if (!match) throw new RangeError();
        const fraction = match[2] || "";
        return [BigInt(match[1] + fraction), 10n ** BigInt(fraction.length)];
    };
    const cents = ([n, d]) => {
        const q = n / d;
        const remainder = 2n * (n % d);
        const amount = q + BigInt(remainder > d || (remainder === d && q % 2n !== 0n));
        if (amount > limit || n < 0n) throw new RangeError();
        return Number(amount);
    };
    const conflicts = {
        orders: ["visits", "conversion", "units"],
        order_value: ["basket_size", "unit_revenue", "units"],
        units: ["visits", "conversion", "basket_size"],
    };
    const blocked = (key, active) => active.some(other =>
        conflicts[key]?.includes(other) || conflicts[other]?.includes(key));

    function inputs(base) {
        const revenue = BigInt(base.cents);
        const orders = BigInt(base.orders || 0);
        const visits = BigInt(base.visits || 0);
        const units = BigInt(base.units || 0);
        const values = {};
        if (orders) {
            values.orders = [orders, 1n];
            values.order_value = [revenue, orders * 100n];
            if (visits) {
                values.visits = [visits, 1n];
                values.conversion = [orders * 100n, visits];
            }
        }
        if (units) {
            values.units = [units, 1n];
            values.unit_revenue = [revenue, units * 100n];
            if (orders) values.basket_size = [units, orders];
        }
        return values;
    }

    function simulate(base, plan) {
        const original = [BigInt(base.cents), 1n];
        const values = inputs(base);
        const active = Object.keys(plan);
        const impacts = {};
        let combined = original;
        for (const key of active) {
            if (!values[key] || blocked(key, active)) throw new RangeError();
            const [mode, raw] = plan[key];
            const [n, d] = decimal(raw);
            const [a, b] = values[key];
            let value;
            if (mode === "goal" && key === "order_value" && n > 0n && active.length === 1 && d <= 100n) {
                const divisor = d * BigInt(base.orders);
                value = [(100n * n + divisor - 1n) / divisor, 100n];
            } else if (mode === "by") {
                value = multiply([a, b], [100n * d + n, 100n * d]);
            } else if (mode === "to") {
                value = [n, d];
            } else throw new RangeError();
            if (value[0] < 0n || (key === "conversion" && value[0] > 100n * value[1])) throw new RangeError();
            const ratio = multiply(value, [b, a]);
            impacts[key] = {value, delta: cents(multiply(original, ratio)) - base.cents};
            combined = multiply(combined, ratio);
        }
        return {cents: cents(combined), impacts};
    }

    if (typeof document === "undefined") {
        if (typeof module !== "undefined") module.exports = {simulate};
        return;
    }

    function mount(panel) {
        const model = JSON.parse(panel.dataset.scenario);
        const select = panel.querySelector("[data-scope]");
        const modeSelect = panel.querySelector("[data-mode]");
        const winner = panel.querySelector("[data-winner]");
        const reset = panel.querySelector("[data-reset]");
        const goal = panel.querySelector("[data-goal]");
        const result = panel.querySelector("[data-result]");
        const delta = panel.querySelector("[data-delta]");
        const warning = panel.querySelector("[data-error]");
        const rows = [...panel.querySelectorAll("[data-key]")].map(row => ({
            row, key: row.dataset.key, input: row.querySelector("input"), mode: row.querySelector("select"),
            old: row.querySelector("[data-old]"), next: row.querySelector("[data-new]"),
            alone: row.querySelector("[data-alone]"), impact: row.querySelector("[data-impact]"),
        }));
        const locale = model.language === "ru" ? "ru-RU" : "en-US";
        const format = new Intl.NumberFormat(locale, {maximumFractionDigits: 2});
        const amount = value => format.format(value / 100);
        const display = (key, [n, d]) => format.format(Number(n) / Number(d)) + (key === "conversion" ? "%" : "");
        const signed = (node, value) => {
            node.textContent = (value > 0 ? "+" : "") + amount(value);
            node.dataset.sign = Math.sign(value);
        };
        let base, values;

        function update(solve = false) {
            const plan = {};
            const separate = modeSelect.value === "separate";
            panel.querySelectorAll("[data-best]").forEach(el => el.hidden = !separate);
            panel.querySelectorAll("[data-joint]").forEach(el => el.hidden = separate);
            winner.textContent = "";
            if (solve) {
                plan.order_value = ["goal", goal.value];
            } else {
                for (const {key, input, mode, row} of rows) {
                    if (row.hidden || (!input.value && !input.validity.badInput)) continue;
                    if (mode.value === "by" && input.valueAsNumber === 0) continue;
                    plan[key] = [mode.value, input.value];
                }
            }
            const active = Object.keys(plan);
            let locked = false;
            for (const item of rows) {
                if (item.row.hidden) continue;
                const disabled = !separate && !active.includes(item.key) && blocked(item.key, active);
                item.input.disabled = item.mode.disabled = disabled;
                locked ||= disabled;
                item.next.textContent = item.alone.textContent = item.impact.textContent = "—";
            }
            panel.querySelector("[data-conflict]").hidden = !locked;
            try {
                let scenario;
                if (separate && active.length) {
                    const impacts = {};
                    for (const key of active) {
                        impacts[key] = simulate(base, {[key]: plan[key]}).impacts[key];
                    }
                    const highest = Math.max(...active.map(key => impacts[key].delta));
                    scenario = {cents: base.cents + highest, impacts};
                    winner.textContent = active.filter(key => impacts[key].delta === highest)
                        .map(key => model.names[key]).join(" · ");
                } else {
                    scenario = simulate(base, plan);
                }
                if (solve) {
                    // Replace other edits only once the target is valid.
                    for (const {key, input, mode} of rows) {
                        mode.value = key === "order_value" ? "to" : "by";
                        input.value = key === "order_value" ?
                            (Number(scenario.impacts.order_value.value[0]) / 100).toFixed(2) : "";
                    }
                }
                for (const item of rows) {
                    if (item.row.hidden || item.input.disabled) continue;
                    const impact = scenario.impacts[item.key];
                    item.next.textContent = display(item.key, impact?.value || values[item.key]);
                    item.alone.textContent = amount(base.cents + (impact?.delta || 0));
                    signed(item.impact, impact?.delta || 0);
                }
                result.textContent = amount(scenario.cents);
                signed(delta, scenario.cents - base.cents);
                warning.hidden = true;
            } catch (error) {
                if (solve) update();
                else result.textContent = delta.textContent = "—";
                warning.hidden = false;
            }
        }

        function initialise(plan) {
            base = select.value === "-1" ? model.bases.total : model.bases.segments[Number(select.value)];
            values = inputs(base);
            panel.querySelector("[data-base]").textContent = amount(base.cents);
            panel.querySelector(".scenario-target").hidden = !base.orders;
            goal.value = plan.order_value?.[0] === "goal" ? plan.order_value[1] : "";
            for (const item of rows) {
                const key = item.key;
                item.row.hidden = !values[key];
                item.mode.value = plan[key]?.[0] === "to" ? "to" : "by";
                item.input.value = plan[key]?.[1] || "";
                if (values[key]) item.old.textContent = display(key, values[key]);
            }
            update(Boolean(goal.value));
        }
        for (const {input, mode} of rows) {
            input.addEventListener("input", () => { goal.value = ""; update(); });
            mode.addEventListener("change", () => { goal.value = input.value = ""; update(); input.focus(); });
        }
        panel.querySelector("[data-solve]").addEventListener("click", () => update(true));
        reset.addEventListener("click", () => initialise({}));
        select.addEventListener("change", () => initialise({}));
        modeSelect.addEventListener("change", () => {
            // Returning to the joint view must never add overlapping alternatives.
            const keys = rows.filter(item => !item.row.hidden && item.input.value).map(item => item.key);
            if (modeSelect.value === "joint" && keys.some(key => blocked(key, keys))) initialise({});
            else update();
        });
        initialise(model.plan);
        panel.hidden = false;
    }
    const start = () => document.querySelectorAll("[data-scenario]").forEach(mount);
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start, {once: true});
    else start();
})();
