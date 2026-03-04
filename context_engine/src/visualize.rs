//! ppr convergence visualizer
//!
//! reads one or more iteration-log csv files produced by the context engine
//! (or by the python ppr baselines) and generates png charts using the plotters
//! library.
//!
//! each csv has columns: iteration, abs_diff, top1_score, elapsed_us
//!
//! usage:
//!
//! ```bash
//! # single convergence plot (absolute difference + top-1 score vs iteration):
//! cargo run --release --bin visualize -- \
//!   --input iter_log_rust.csv \
//!   --output experiments/plots/convergence_rust.png \
//!   --title "rust ppr convergence (depth=12, 4 threads)"
//!
//! # compare multiple runs on one chart:
//! cargo run --release --bin visualize -- \
//!   --input iter_rust_t1.csv --label "rust 1t" \
//!   --input iter_rust_t4.csv --label "rust 4t" \
//!   --input iter_python.csv  --label "python seq" \
//!   --output experiments/plots/convergence_compare.png \
//!   --title "ppr convergence comparison"
//! ```

use plotters::prelude::*;
use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader};

// data model

/// one row from the iteration log csv.
struct IterRow {
    iteration: u32,
    abs_diff: f64,
    top1_score: f64,
    _elapsed_us: u64,
}

/// a named series of iteration rows (one csv file = one series).
struct Series {
    label: String,
    rows: Vec<IterRow>,
}

// csv parsing

/// parse an iteration-log csv into a list of IterRow structs.
///
/// expected format (first line is a header, skipped):
///   iteration,abs_diff,top1_score,elapsed_us
///   1,1.700000000000e0,4.250000000000e-1,81
///   2,1.445000000000e0,4.510416666667e-1,175
fn parse_csv(path: &str) -> Result<Vec<IterRow>, Box<dyn Error>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut rows = Vec::new();

    for (i, line) in reader.lines().enumerate() {
        let line = line?;
        // skip header
        if i == 0 {
            continue;
        }
        let parts: Vec<&str> = line.trim().split(',').collect();
        if parts.len() < 4 {
            continue;
        }
        rows.push(IterRow {
            iteration: parts[0].parse()?,
            abs_diff: parts[1].parse()?,
            top1_score: parts[2].parse()?,
            _elapsed_us: parts[3].parse()?,
        });
    }
    Ok(rows)
}

// argument parsing (manual, no clap dependency needed for this small binary)

struct CliArgs {
    inputs: Vec<String>,
    labels: Vec<String>,
    output: String,
    title: String,
}

fn parse_args() -> Result<CliArgs, Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    let mut inputs = Vec::new();
    let mut labels = Vec::new();
    let mut output = String::from("convergence.png");
    let mut title = String::from("PPR Convergence");

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => {
                i += 1;
                inputs.push(args[i].clone());
            }
            "--label" => {
                i += 1;
                labels.push(args[i].clone());
            }
            "--output" => {
                i += 1;
                output = args[i].clone();
            }
            "--title" => {
                i += 1;
                title = args[i].clone();
            }
            other => {
                return Err(format!("Unknown argument: {}", other).into());
            }
        }
        i += 1;
    }

    if inputs.is_empty() {
        return Err("At least one --input <csv> is required".into());
    }

    // fill missing labels with filenames
    while labels.len() < inputs.len() {
        let path = &inputs[labels.len()];
        let name = path.rsplit('/').next().unwrap_or(path);
        labels.push(name.replace(".csv", ""));
    }

    Ok(CliArgs {
        inputs,
        labels,
        output,
        title,
    })
}

// color palette

/// return a distinct color for each series index.
fn series_color(idx: usize) -> RGBColor {
    const PALETTE: [RGBColor; 6] = [
        RGBColor(31, 119, 180),   // blue
        RGBColor(255, 127, 14),   // orange
        RGBColor(44, 160, 44),    // green
        RGBColor(214, 39, 40),    // red
        RGBColor(148, 103, 189),  // purple
        RGBColor(140, 86, 75),    // brown
    ];
    PALETTE[idx % PALETTE.len()]
}

// chart drawing

/// draw a dual-panel png chart:
///   top panel:  absolute difference (convergence residual) vs iteration (log scale y-axis)
///   bottom panel: top-1 ppr score vs iteration
fn draw_chart(
    all_series: &[Series],
    output: &str,
    title: &str,
) -> Result<(), Box<dyn Error>> {
    let root = BitMapBackend::new(output, (1000, 700)).into_drawing_area();
    root.fill(&WHITE)?;

    // split into two vertical panels
    let (upper, lower) = root.split_vertically(350);

    // compute axis ranges across all series
    let max_iter = all_series
        .iter()
        .flat_map(|s| s.rows.iter().map(|r| r.iteration))
        .max()
        .unwrap_or(1);

    let min_diff = all_series
        .iter()
        .flat_map(|s| s.rows.iter().map(|r| r.abs_diff))
        .fold(f64::MAX, f64::min)
        .max(1e-15);

    let max_diff = all_series
        .iter()
        .flat_map(|s| s.rows.iter().map(|r| r.abs_diff))
        .fold(0.0_f64, f64::max)
        .max(1e-10);

    let min_score = all_series
        .iter()
        .flat_map(|s| s.rows.iter().map(|r| r.top1_score))
        .fold(f64::MAX, f64::min)
        .max(0.0);

    let max_score = all_series
        .iter()
        .flat_map(|s| s.rows.iter().map(|r| r.top1_score))
        .fold(0.0_f64, f64::max)
        .max(1e-10);

    // upper panel: absolute difference (log scale)
    let upper_title = format!("{} - absolute difference residual", title);
    let mut chart_upper = ChartBuilder::on(&upper)
        .caption(&upper_title, ("sans-serif", 18).into_font())
        .margin(15)
        .x_label_area_size(35)
        .y_label_area_size(60)
        .build_cartesian_2d(
            1u32..max_iter,
            (min_diff * 0.5..max_diff * 2.0).log_scale(),
        )?;

    chart_upper
        .configure_mesh()
        .x_desc("iteration")
        .y_desc("absolute difference (log)")
        .draw()?;

    for (idx, series) in all_series.iter().enumerate() {
        let color = series_color(idx);
        chart_upper
            .draw_series(LineSeries::new(
                series.rows.iter().map(|r| (r.iteration, r.abs_diff)),
                color.stroke_width(2),
            ))?
            .label(&series.label)
            .legend(move |(x, y)| {
                PathElement::new(vec![(x, y), (x + 20, y)], color.stroke_width(2))
            });
    }

    chart_upper
        .configure_series_labels()
        .background_style(WHITE.mix(0.8))
        .border_style(BLACK)
        .position(SeriesLabelPosition::UpperRight)
        .draw()?;

    // lower panel: top-1 score
    let lower_title = format!("{} - top-1 score", title);
    let score_margin = (max_score - min_score).max(1e-10) * 0.1;
    let mut chart_lower = ChartBuilder::on(&lower)
        .caption(&lower_title, ("sans-serif", 18).into_font())
        .margin(15)
        .x_label_area_size(35)
        .y_label_area_size(60)
        .build_cartesian_2d(
            1u32..max_iter,
            (min_score - score_margin)..(max_score + score_margin),
        )?;

    chart_lower
        .configure_mesh()
        .x_desc("iteration")
        .y_desc("top-1 ppr score")
        .draw()?;

    for (idx, series) in all_series.iter().enumerate() {
        let color = series_color(idx);
        chart_lower
            .draw_series(LineSeries::new(
                series.rows.iter().map(|r| (r.iteration, r.top1_score)),
                color.stroke_width(2),
            ))?
            .label(&series.label)
            .legend(move |(x, y)| {
                PathElement::new(vec![(x, y), (x + 20, y)], color.stroke_width(2))
            });
    }

    chart_lower
        .configure_series_labels()
        .background_style(WHITE.mix(0.8))
        .border_style(BLACK)
        .position(SeriesLabelPosition::UpperRight)
        .draw()?;

    root.present()?;
    println!("Saved: {}", output);
    Ok(())
}

// main

fn main() -> Result<(), Box<dyn Error>> {
    let cli = parse_args()?;

    // parse all input csvs
    let mut all_series: Vec<Series> = Vec::new();
    for (i, path) in cli.inputs.iter().enumerate() {
        let rows = parse_csv(path)?;
        println!(
            "Loaded {} iterations from '{}' (label: {})",
            rows.len(),
            path,
            cli.labels[i]
        );
        all_series.push(Series {
            label: cli.labels[i].clone(),
            rows,
        });
    }

    // draw the chart
    draw_chart(&all_series, &cli.output, &cli.title)?;
    Ok(())
}
