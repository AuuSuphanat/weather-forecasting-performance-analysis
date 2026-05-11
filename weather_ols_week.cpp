// weather_ols_week.cpp
// Monthly Average Temperature Forecast | OLS AR-1 per Month | OpenMP Parallel
// Compile: g++ -O2 -fopenmp -std=c++17 -o weather_ols_week weather_ols_week.cpp
// Run:     ./weather_ols_week illinois_temperature_by_region.csv [options]
//
// Options:
//   --threads N       Number of OpenMP threads
//   --out FILE        Output CSV path (default: forecast_monthly.csv)

#include <algorithm>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <omp.h>
#include <sstream>
#include <string>
#include <vector>

static const double MISSING       = -9999.0;
static const int    MIN_ROWS      = 3;

// ── CSV helpers ───────────────────────────────────────────────────────────────
static std::vector<std::string> split_csv(const std::string& line) {
    std::vector<std::string> f; std::string field; bool q = false;
    for (char c : line) {
        if (c == '"') { q = !q; continue; }
        if (c == ',' && !q) { f.push_back(field); field.clear(); }
        else field += c;
    }
    f.push_back(field);
    return f;
}

static double parse_double(const std::string& s) {
    if (s.empty() || s == "NA" || s == "nan" || s == "NaN") return MISSING;
    try { return std::stod(s); } catch (...) { return MISSING; }
}

static std::string date_of(const std::string& ts) {
    return ts.size() >= 10 ? ts.substr(0, 10) : ts;
}

// ── OLS AR(1): fit y(t+1) = β₀ + β₁·y(t) ────────────────────────────────────
static bool fit_ols(const std::vector<double>& vals, double beta[2]) {
    double s1 = 0, sx = 0, sx2 = 0, sy = 0, sxy = 0;
    int cnt = 0;
    for (int i = 0; i + 1 < (int)vals.size(); ++i) {
        if (vals[i] == MISSING || vals[i + 1] == MISSING) continue;
        double x = vals[i], y = vals[i + 1];
        s1++; sx += x; sx2 += x * x; sy += y; sxy += x * y; cnt++;
    }
    if (cnt < MIN_ROWS) return false;
    double det = s1 * sx2 - sx * sx;
    if (std::abs(det) < 1e-12) return false;
    beta[0] = (sy * sx2 - sxy * sx) / det;
    beta[1] = (s1 * sxy - sx * sy)  / det;
    return true;
}

// ── Daily record ──────────────────────────────────────────────────────────────
struct DayRecord {
    std::string date;
    double tavg, tmax, tmin;
};

// ── Result ────────────────────────────────────────────────────────────────────
struct Result {
    std::string sid, name;
    double monthly_pred[12];
    int    target_year = 0;
    bool valid = false;
};

int main(int argc, char* argv[]) {
    const char* csv_path   = (argc >= 2) ? argv[1] : "illinois_temperature_by_region.csv";
    int   n_threads        = omp_get_max_threads();
    std::string out_path   = "forecast_monthly.csv";

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if      (a == "--threads" && i + 1 < argc) { n_threads = std::stoi(argv[++i]); }
        else if (a == "--out"     && i + 1 < argc) { out_path = argv[++i]; }
    }
    omp_set_num_threads(n_threads);

    // ── Load CSV ──────────────────────────────────────────────────────────────
    std::ifstream fin(csv_path);
    if (!fin.is_open()) { std::cerr << "Cannot open: " << csv_path << "\n"; return 1; }

    std::string hline; std::getline(fin, hline);
    auto header = split_csv(hline);
    int col_sid = -1, col_name = -1, col_time = -1, col_temp = -1;
    for (int i = 0; i < (int)header.size(); ++i) {
        if (header[i] == "station_id")   col_sid  = i;
        if (header[i] == "station_name") col_name = i;
        if (header[i] == "time")         col_time = i;
        if (header[i] == "temp")         col_temp = i;
    }
    if (col_sid < 0 || col_time < 0 || col_temp < 0) {
        std::cerr << "Missing required columns (station_id / time / temp).\n"; return 1;
    }

    // Group hourly readings: station_id -> date -> [temps]
    std::map<std::string, std::map<std::string, std::vector<double>>> hourly;
    std::map<std::string, std::string> station_names;
    std::string line;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        auto f = split_csv(line);
        if ((int)f.size() <= std::max({col_sid, col_time, col_temp})) continue;
        double t = parse_double(f[col_temp]);
        if (t == MISSING) continue;
        std::string sid  = f[col_sid];
        std::string date = date_of(f[col_time]);
        hourly[sid][date].push_back(t);
        if (col_name >= 0 && col_name < (int)f.size())
            station_names[sid] = f[col_name];
    }
    fin.close();

    // ── Aggregate to daily records ────────────────────────────────────────────
    std::map<std::string, std::vector<DayRecord>> station_days;
    for (auto& [sid, date_map] : hourly) {
        auto& days = station_days[sid];
        for (auto& [date, temps] : date_map) {
            double sum = 0, mx = -1e9, mn = 1e9;
            for (double v : temps) { sum += v; mx = std::max(mx, v); mn = std::min(mn, v); }
            days.push_back({date, sum / (double)temps.size(), mx, mn});
        }
        // map is ordered by key so dates are already sorted
    }

    // ── Parallel forecast per station ─────────────────────────────────────────
    std::vector<std::string> sids;
    for (auto& [sid, _] : station_days) sids.push_back(sid);
    int n = (int)sids.size();
    std::vector<Result> results(n);

    std::cout << "=== Monthly Forecast (OLS AR-1 per Month) | OpenMP | threads=" << n_threads
              << " ===\n\n";

    double t0 = omp_get_wtime();

    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < n; ++i) {
        auto& r = results[i];
        r.sid  = sids[i];
        r.name = station_names.count(sids[i]) ? station_names.at(sids[i]) : sids[i];

        const auto& days = station_days.at(sids[i]);
        if (days.empty()) continue;

        // Aggregate daily records to monthly averages per year
        struct MS { double sum = 0; int cnt = 0; };
        std::map<int, std::array<MS, 12>> by_year;
        for (auto& day : days) {
            if (day.tavg == MISSING) continue;
            int yr = std::stoi(day.date.substr(0, 4));
            int mo = std::stoi(day.date.substr(5, 2)) - 1;
            by_year[yr][mo].sum += day.tavg;
            by_year[yr][mo].cnt++;
        }
        if (by_year.empty()) continue;

        r.target_year = by_year.rbegin()->first + 1;

        bool any_valid = false;
        for (int m = 0; m < 12; ++m) {
            // Sequence of same-month annual averages across years
            std::vector<double> seq;
            for (auto& [yr, arr] : by_year)
                seq.push_back(arr[m].cnt > 0 ? arr[m].sum / arr[m].cnt : MISSING);

            double beta[2];
            if (!fit_ols(seq, beta)) { r.monthly_pred[m] = MISSING; continue; }

            // Find last non-missing value for this month
            double last_val = MISSING;
            for (int j = (int)seq.size() - 1; j >= 0; --j)
                if (seq[j] != MISSING) { last_val = seq[j]; break; }
            if (last_val == MISSING) { r.monthly_pred[m] = MISSING; continue; }

            r.monthly_pred[m] = beta[0] + beta[1] * last_val;
            any_valid = true;
        }
        r.valid = any_valid;
    }

    double elapsed = omp_get_wtime() - t0;

    // ── Pre-compute dates and monthly buckets for all valid results ───────────
    static const char* MON_NAMES[] = {
        "Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"
    };

    // ── Write forecast CSV ────────────────────────────────────────────────────
    std::ofstream fout(out_path);
    fout << "station_id,station_name,year_month,forecast_avg_temp_c\n";
    for (auto& r : results) {
        if (!r.valid) continue;
        for (int m = 0; m < 12; ++m) {
            if (r.monthly_pred[m] == MISSING) continue;
            char ym[8]; snprintf(ym, sizeof(ym), "%04d-%02d", r.target_year, m + 1);
            fout << r.sid << "," << r.name << "," << ym << ","
                 << std::fixed << std::setprecision(2) << r.monthly_pred[m] << "\n";
        }
    }
    fout.close();

    // ── Console: monthly average table ───────────────────────────────────────
    int valid = 0;
    std::cout << std::left << std::setw(10) << "Station"
              << std::setw(26) << "Name";
    for (auto& m : MON_NAMES) std::cout << std::setw(7) << m;
    std::cout << "\n" << std::string(148, '-') << "\n";

    for (auto& r : results) {
        if (!r.valid) continue; ++valid;
        std::cout << std::left << std::setw(10) << r.sid
                  << std::setw(26) << r.name.substr(0, 24);
        for (int m = 0; m < 12; ++m) {
            if (r.monthly_pred[m] != MISSING)
                std::cout << std::fixed << std::setprecision(1)
                          << std::setw(7) << r.monthly_pred[m];
            else
                std::cout << std::setw(7) << "N/A";
        }
        std::cout << "\n";
    }
    std::cout << "\n" << std::string(148, '-') << "\n";
    std::cout << "Stations: " << valid << "/" << n
              << "  |  Target year: " << (valid > 0 ? results[0].target_year : 0)
              << "  |  Time: " << std::fixed << std::setprecision(3) << elapsed << "s"
              << "  |  Threads: " << n_threads << "\n"
              << "CSV written to: " << out_path << "\n";

    // ── Write HTML chart ──────────────────────────────────────────────────────
    std::string html_path = out_path.substr(0, out_path.rfind('.')) + ".html";
    std::ofstream html(html_path);

    int target_year = 0;
    for (auto& r : results) { if (r.valid) { target_year = r.target_year; break; } }

    html << R"(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Monthly Temperature Forecast - Illinois</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4/dist/chart.umd.min.js"></script>
<style>
  body { font-family: Arial, sans-serif; background: #1a1a2e; color: #eee; margin: 0; padding: 20px; }
  h2   { text-align: center; color: #e0d7ff; }
  .wrap { max-width: 1200px; margin: auto; background: #16213e; border-radius: 12px; padding: 20px; }
  canvas { display: block; }
  .info { text-align: center; font-size: 0.85em; color: #aaa; margin-top: 10px; }
</style>
</head>
<body>
<div class="wrap">
  <h2 id="title">Monthly Average Temperature Forecast (OLS AR-1 per Month)</h2>
  <canvas id="chart" height="80"></canvas>
  <p class="info">Hover over lines for details &nbsp;|&nbsp; Click legend to toggle stations</p>
</div>
<script>
)";

    html << "const labels = [\"Jan\",\"Feb\",\"Mar\",\"Apr\",\"May\",\"Jun\","
         << "\"Jul\",\"Aug\",\"Sep\",\"Oct\",\"Nov\",\"Dec\"];\n";

    // Colour palette
    static const char* COLORS[] = {
        "#ff6384","#36a2eb","#ffce56","#4bc0c0","#9966ff",
        "#ff9f40","#c9cbcf","#7fff00","#ff69b4","#00ced1"
    };
    int nc = sizeof(COLORS) / sizeof(COLORS[0]);

    html << "const datasets = [\n";
    int ci = 0;
    for (auto& r : results) {
        if (!r.valid) continue;
        html << "  { label: \"" << r.sid << " - " << r.name << "\",\n"
             << "    data: [";
        for (int m = 0; m < 12; ++m) {
            if (m) html << ",";
            if (r.monthly_pred[m] != MISSING)
                html << std::fixed << std::setprecision(2) << r.monthly_pred[m];
            else
                html << "null";
        }
        html << "],\n"
             << "    borderColor: \"" << COLORS[ci % nc] << "\","
             << " backgroundColor: \"" << COLORS[ci % nc] << "22\","
             << " borderWidth: 1.5, pointRadius: 3, fill: false, tension: 0.3 },\n";
        ++ci;
    }
    html << "];\n";

    html << R"(
new Chart(document.getElementById('chart'), {
  type: 'line',
  data: { labels, datasets },
  options: {
    responsive: true,
    interaction: { mode: 'index', intersect: false },
    plugins: {
      legend: { labels: { color: '#ddd', boxWidth: 14 } },
      tooltip: {
        callbacks: {
          label: ctx => ctx.dataset.label + ': ' + ctx.parsed.y.toFixed(1) + ' °C'
        }
      }
    },
    scales: {
      x: {
        ticks: { color: '#aaa', maxTicksLimit: 13 },
        grid:  { color: '#333' }
      },
      y: {
        title: { display: true, text: 'Avg Temp (°C)', color: '#ccc' },
        ticks: { color: '#aaa' },
        grid:  { color: '#333' }
      }
    }
  }
});
</script>
</body>
</html>
)";
    html.close();
    std::cout << "HTML chart written to: " << html_path << "\n";
    return 0;
}