# UI design guide

## Approved reference

The client's CreditWise AI image is final: a light blue page with soft waves at the top, a centered bar-chart logo and title, a white form card with two rows of four fields, a gradient button, a results card, three icon tiles and a light blue Key Drivers card. The built version is in `assets/screenshots/02_individual_result.png`.

## Where the app differs, and why

| Reference image | App | Reason |
|---|---|---|
| ₹ amounts | $ | The model learned from US loans. The brief asks for USD throughout |
| Existing Debt | Debt-to-Income Ratio | The data has the ratio, not total debt |
| Credit History on the main grid | Moved to Additional Credit Information. Credit Score takes its place | Credit score matters more to the model |
| Approval Confidence 92.7% | Estimated Repayment Probability | The model does not predict approval |
| XGBoost (with SHAP) | The selected model's real name | The winner is decided by results |
| No mode switch | Two-option switch under the title | Required for CSV assessment |
| | Loss, profit, installment, break-even and policy status added to the results card | Required by the brief |

## Style

| Use | Color |
|---|---|
| Primary, deep, navy | #0969DA, #0754B8, #071D49 |
| Light blue, background | #E8F3FF, #F5F9FD |
| Low, medium, high risk | #16803C, #D97706, #DC2626 |
| Medium risk text | #9A4F00, darker so it is readable |

Titles use a slightly deeper navy, #03114A, to match the image. The font is Noto Sans, served from `static/` (SIL Open Font License). Icons are original line drawings in `ui/components.py`. Risk is always shown as a word as well as a color.

## Structure

One page and one entry point, `app.py`. There is no `pages/` folder, sidebar, login or chatbot.

1. Header and mode switch
2. Form or CSV upload
3. Results, shown only after an analysis
4. Expandable analysis of those results
5. Technical sections, collapsed

## Styling rules for later changes

- Attach CSS to container keys (`st-key-...`) first. Streamlit supports them.
- A few rules use `data-testid` or ARIA roles, for example to hide the number steppers. Check these after a Streamlit upgrade. If one breaks, only looks are affected.
- Streamlit removes inline SVG, so icons are embedded as images.

## Responsive layout

Under 820 px the result sections and icon tiles stack, small tiles form two columns and type gets smaller. Checked at 1536 px and 390 px wide, with no sideways scrolling.
