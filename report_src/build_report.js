const fs = require('fs');
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, HeadingLevel,
  AlignmentType, WidthType, ShadingType, BorderStyle, LevelFormat, PageBreak } = require('docx');

const M = JSON.parse(fs.readFileSync('model/metrics.json'));
const rows = fs.readFileSync('model/model_comparison.csv', 'utf8').trim().split('\n').slice(1).map(l => l.split(','));
const buckets = fs.readFileSync('model/risk_buckets.csv', 'utf8').trim().split('\n').slice(1)
  .map(l => l.match(/"([^"]+)",(\d+),([\d.]+),([\d.]+)/));
const FONT = 'Calibri';
const f3 = v => Number(v).toFixed(3);
const pct = v => (Number(v) * 100).toFixed(1) + '%';

const p = (text, o = {}) => new Paragraph({ spacing: { after: 120, line: 276 }, ...o.para,
  children: [new TextRun({ text, font: FONT, size: 22, ...o.run })] });
const rich = (parts) => new Paragraph({ spacing: { after: 120, line: 276 },
  children: parts.map(([t, b]) => new TextRun({ text: t, bold: !!b, font: FONT, size: 22 })) });
const bullet = (parts) => new Paragraph({ numbering: { reference: 'bul', level: 0 }, spacing: { after: 80, line: 276 },
  children: (Array.isArray(parts) ? parts : [[parts]]).map(([t, b]) => new TextRun({ text: t, bold: !!b, font: FONT, size: 22 })) });
const h1 = t => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const h2 = t => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });

function img(name, caption, width = 600) {
  const buf = fs.readFileSync(`charts/${name}.png`);
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
      children: [new ImageRun({ type: 'png', data: buf, transformation: { width, height: Math.round(width * h / w) },
        altText: { title: caption, description: caption, name } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
      children: [new TextRun({ text: caption, italics: true, font: FONT, size: 18, color: '555555' })] }),
  ];
}

const border = { style: BorderStyle.SINGLE, size: 4, color: 'BFBFBF' };
const borders = { top: border, bottom: border, left: border, right: border };
function table(header, body, widths, opts = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (t, i, head, hl) => new TableCell({
    borders, width: { size: widths[i], type: WidthType.DXA },
    shading: head ? { fill: '264653', type: ShadingType.CLEAR, color: 'auto' } : hl ? { fill: 'E3F2EF', type: ShadingType.CLEAR, color: 'auto' } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({ alignment: i === 0 || opts.leftAll ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: [new TextRun({ text: String(t), font: FONT, size: 19, bold: head || hl, color: head ? 'FFFFFF' : '000000' })] })] });
  return new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: header.map((t, i) => cell(t, i, true)) }),
      ...body.map((r, ri) => new TableRow({ cantSplit: true, children: r.map((t, i) => cell(t, i, false, ri === 0 && opts.hlFirst)) }))] });
}
const gap = () => new Paragraph({ spacing: { after: 120 }, children: [] });

const bm = M.best_metrics, [tn, fp, fn, tp] = M.tn_fp_fn_tp;
const fi = Object.entries(M.feature_importance);
const FL = { rev_util: 'Revolving credit utilisation', late_90: 'Times 90+ days late', late_30_59: 'Times 30–59 days late',
  late_60_89: 'Times 60–89 days late', debt_ratio: 'Debt-to-income ratio', open_credit: 'Open credit lines', age: 'Age',
  monthly_inc: 'Monthly income', dependents: 'Dependents', real_estate: 'Real-estate loans (dropped)' };

const kids = [];
// ---- title
kids.push(new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun('Credit Default Risk Model')] }));
kids.push(new Paragraph({ spacing: { after: 240 }, border: { bottom: { style: BorderStyle.SINGLE, size: 8, color: '2A9D8F', space: 6 } },
  children: [new TextRun({ text: 'Project summary, model comparison and findings', font: FONT, size: 26, color: '555555' })] }));

// ---- 1
kids.push(h1('1. Objective and outcome'));
kids.push(p('The goal was to build an end-to-end machine-learning system that takes an applicant’s financial profile and predicts whether they are at risk of credit default within two years, and to wrap it in an interactive Streamlit app. Nine model configurations were trained and compared on the supplied benchmark dataset.'));
kids.push(table(['Headline result', 'Value'], [
  ['Selected model', M.best_model],
  ['ROC-AUC (hold-out test set)', f3(bm['ROC-AUC'])],
  ['Accuracy', pct(bm.Accuracy)],
  ['Precision / Recall / F1', `${pct(bm.Precision)} / ${pct(bm.Recall)} / ${pct(bm.F1)}`],
  ['5-fold cross-validated AUC (training set)', f3(bm['CV AUC (mean)'])],
], [4400, 4960], { leftAll: true }));
kids.push(gap());

// ---- 2
kids.push(h1('2. Data and cleaning'));
kids.push(p(`The dataset contains ${M.raw_rows.toLocaleString()} customers and ${M.raw_cols - 1} predictors plus the target dlq_2yrs (1 = seriously delinquent / defaulted within two years). The classes are balanced (${M.class_counts['0'].toLocaleString()} vs ${M.class_counts['1'].toLocaleString()}). There were no null cells, but several data-quality problems were found and handled:`));
kids.push(table(['Issue found', 'Rows affected', 'Action taken'], [
  ['Exact duplicate rows', M.duplicate_rows, 'Removed (' + M.clean_rows.toLocaleString() + ' rows remain)'],
  ['Placeholder codes 96 / 98 in the three “times late” columns', M.special_code_rows, 'Not real counts. Set to 0 and flagged with a new binary feature (these rows default ~94% of the time, so the signal is kept)'],
  ['Revolving utilisation far above 1 (max 22,000)', M.rev_util_gt_1_5_rows + ' with value > 1.5', 'Capped at 2.0 (over-limit customers default ~85% of the time)'],
  ['Debt ratio is an absolute amount when income is 0 (max 61,106)', M.zero_income_rows + ' with zero income', 'Debt ratio set to unknown and filled with 0.35; added “income missing” flag; capped at 5.0 otherwise'],
  ['Extreme monthly income (max 250,000)', 'Top ~0.5%', 'Capped at 30,000'],
  ['Column real_estate (real-estate loans)', 'Whole column', 'Dropped: permutation importance of 0.000 and no AUC change when removed (' + f3(M.ablation_real_estate.auc_with) + ' with vs ' + f3(M.ablation_real_estate.auc_without) + ' without)'],
], [3300, 1700, 4360], { leftAll: true }));
kids.push(gap());
kids.push(p('Engineered features added: total_late (sum of the three late-payment counts), income_per_person (income ÷ household size), income_missing and late_code_flag. All cleaning is performed inside the saved model pipeline, so the Streamlit app applies identical transformations at prediction time.'));
kids.push(...img('01_class_balance', 'Figure 1. Target distribution (balanced benchmark data)', 330));

// ---- 3
kids.push(h1('3. Exploratory findings'));
kids.push(bullet([['Payment history and card utilisation dominate. ', true], ['Default rate climbs steeply with the number of late payments and with revolving utilisation (correlation with the target: utilisation 0.47, total late payments 0.43).']]));
kids.push(bullet([['Age is protective. ', true], [`Default rate falls from ${M.default_rate_by_age['18-30'].toFixed(1)}% for ages 18–30 to ${M.default_rate_by_age['70+'].toFixed(1)}% for 70+.`]]));
kids.push(bullet([['Income and debt ratio are weak on their own. ', true], ['Correlations are small (−0.12 and 0.07), though they contribute in combination with other features.']]));
kids.push(...img('03_default_rate_drivers', 'Figure 2. Default rate by late-payment counts and age band'));
kids.push(...img('04_correlation_heatmap', 'Figure 3. Correlation heatmap of engineered features and the target', 560));
kids.push(...img('02_feature_distributions', 'Figure 4. Feature distributions by outcome after outlier capping'));
kids.push(...img('05_outlier_capping', 'Figure 5. Effect of outlier capping (log scale)'));

// ---- 4
kids.push(h1('4. Model comparison'));
kids.push(p('Each model sits inside the same pipeline (feature engineering, then scaling where required) and was trained on 80% of the data (' + M.train_rows.toLocaleString() + ' rows) and evaluated on a stratified 20% hold-out set (' + M.test_rows.toLocaleString() + ' rows). Cross-validated AUC uses 5 stratified folds on the training set only. Hist Gradient Boosting and Random Forest were additionally tuned with randomised search.'));
kids.push(table(['Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC', 'CV AUC'],
  rows.map(r => [r[0], f3(r[3]), f3(r[4]), f3(r[5]), f3(r[6]), f3(r[7]), f3(r[1])]),
  [2860, 1100, 1100, 1000, 1000, 1150, 1150], { hlFirst: true }));
kids.push(p('Table 1. Hold-out test-set metrics, sorted by ROC-AUC (best first, highlighted).', { run: { italics: true, size: 18, color: '555555' } }));
kids.push(...img('06_model_comparison_bar', 'Figure 6. Metrics by model on the hold-out set'));
kids.push(...img('07_model_metric_heatmap', 'Figure 7. Model × metric heatmap', 470));
kids.push(...img('08_roc_curves', 'Figure 8. ROC curves for all models', 430));
kids.push(...img('10_cv_auc', 'Figure 9. Cross-validated AUC (mean ± standard deviation)', 460));
kids.push(h2('How to read the comparison'));
kids.push(bullet([['Tree-boosting models lead, but the margin is small. ', true], [`The best AUC is ${f3(bm['ROC-AUC'])} against ${f3(rows.find(r => r[0] === 'Logistic Regression')[7])} for logistic regression. Gradient Boosting, Hist Gradient Boosting and their tuned versions are effectively tied (differences of about 0.001 are inside the cross-validation spread of ±0.006).`]]));
kids.push(bullet([['Single trees and KNN are weakest. ', true], ['Decision Tree and K-Nearest Neighbors had the lowest AUC and recall.']]));
kids.push(bullet([['Tuning gave no meaningful gain. ', true], ['Default settings were already near the ceiling for these ten raw inputs, which suggests the limit is the information in the data, not the algorithm.']]));
kids.push(bullet([['Caveat on selection. ', true], ['The final model was picked using hold-out AUC, so its reported score is very slightly optimistic. Cross-validated AUC (' + f3(bm['CV AUC (mean)']) + ') is the more conservative estimate.']]));

// ---- 5
kids.push(h1('5. Selected model: ' + M.best_model));
kids.push(p(`On the ${M.test_rows.toLocaleString()} unseen test customers the model correctly identified ${tp.toLocaleString()} of ${(tp + fn).toLocaleString()} defaulters (recall ${pct(bm.Recall)}) and ${tn.toLocaleString()} of ${(tn + fp).toLocaleString()} non-defaulters. It produced ${fp} false alarms and missed ${fn} defaulters.`));
kids.push(...img('09_confusion_matrix', 'Figure 10. Confusion matrix on the hold-out set', 330));
kids.push(h2('Probability quality'));
kids.push(table(['Predicted probability', 'Customers', 'Average predicted', 'Actual default rate'],
  buckets.map(b => [b[1].replace('(-0.001', '[0.0'), b[2], pct(b[4]), pct(b[3])]), [2800, 2000, 2280, 2280]));
kids.push(p('Table 2. Predicted risk versus observed default rate (test set).', { run: { italics: true, size: 18, color: '555555' } }));
kids.push(p('Predicted and actual rates agree closely in every bucket, so the probability shown in the app can be used to rank applicants by relative risk with confidence.'));
kids.push(...img('13_risk_buckets', 'Figure 11. Actual default rate by predicted-probability bucket', 400));
kids.push(h2('Choosing a threshold'));
kids.push(p('The app flags an applicant as “at risk” when the probability is at least 0.50, which suits balanced data. A lender who cares more about missing defaulters can lower the threshold (higher recall, more false alarms); one who cares about rejecting good customers can raise it. The app exposes this as a slider.'));
kids.push(...img('12_threshold_tradeoff', 'Figure 12. Precision, recall and F1 as the threshold changes', 400));

// ---- 6
kids.push(h1('6. What drives the predictions'));
kids.push(...img('11_feature_importance', 'Figure 13. Permutation importance on the hold-out set (AUC lost when a feature is shuffled)', 440));
kids.push(table(['Rank', 'Feature', 'AUC drop when shuffled'],
  fi.map(([k, v], i) => [i + 1, FL[k] || k, v.toFixed(4)]), [1000, 5000, 3360]));
kids.push(p('Table 3. Permutation importance (higher means more influential).', { run: { italics: true, size: 18, color: '555555' } }));
kids.push(p('Credit-card utilisation and the severity/frequency of past late payments account for nearly all of the predictive power. Age, income, debt ratio and open credit lines add small but real signal.'));

// ---- 7
kids.push(h1('7. Key findings'));
kids.push(bullet('Past payment behaviour is the best predictor of future default: even one 90+ day delinquency is a strong warning sign, and the late-payment counts are three of the top four features.'));
kids.push(bullet('Customers using most or all of their revolving credit limit are much more likely to default, and those over their limit even more so.'));
kids.push(bullet('Younger borrowers default more often than older ones in this dataset, even after accounting for other factors in the model.'));
kids.push(bullet('Model choice matters less than data quality: handling the 96/98 codes, zero-income rows and extreme values was essential, while swapping algorithms moved AUC by under 0.015.'));
kids.push(bullet('A simple logistic regression reaches about 99% of the best model’s AUC and is fully explainable, a reasonable alternative where regulators require transparent scorecards.'));

// ---- 8
kids.push(h1('8. Limitations and responsible use'));
kids.push(bullet([['Balanced sample. ', true], ['The data is 50% defaulters; real portfolios typically see far fewer (often single-digit percentages). Predicted probabilities therefore read higher than real-world default rates and should be used for ranking and relative risk, not as literal default chances. Recalibration on production data is needed before real use.']]));
kids.push(bullet([['Limited inputs. ', true], ['Only ten raw variables are available. No loan amount, purpose, employment history or time trend is included.']]));
kids.push(bullet([['Fairness. ', true], ['Age is a model input. In many jurisdictions age (and some other attributes) is restricted in credit decisions, so a legal and fairness review is required before any lending use.']]));
kids.push(bullet([['Decision support only. ', true], ['The tool is meant to support, not replace, human underwriting.']]));

// ---- 9
kids.push(h1('9. Project files and how to run'));
kids.push(table(['File', 'Purpose'], [
  ['credit_utils.py', 'Shared data cleaning and feature engineering'],
  ['train_model.py', 'EDA charts, model comparison, tuning, saves the best model'],
  ['app.py', 'Streamlit application (prediction, performance and data-insight tabs)'],
  ['model/', 'credit_model.joblib, metrics.json, comparison and importance tables'],
  ['charts/', 'All 13 charts as PNG'],
  ['data/', 'Original dataset'],
], [2800, 6560], { leftAll: true }));
kids.push(gap());
kids.push(p('Run: pip install -r requirements.txt, then python train_model.py (optional, the trained model is included), then streamlit run app.py.'));

const doc = new Document({
  creator: 'Credit Risk Project', title: 'Credit Default Risk Model – Summary',
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: 'Title', name: 'Title', basedOn: 'Normal', run: { font: FONT, size: 52, bold: true, color: '264653' }, paragraph: { spacing: { before: 0, after: 80 }, keepNext: true } },
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 32, bold: true, color: '264653' }, paragraph: { spacing: { before: 360, after: 140 }, keepNext: true, outlineLevel: 0 } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 25, bold: true, color: '2A9D8F' }, paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ] },
  numbering: { config: [{ reference: 'bul', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{ properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1260, right: 1440, bottom: 1260, left: 1440 } } }, children: kids }],
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync('Credit_Risk_Model_Summary.docx', b); console.log('ok'); });
