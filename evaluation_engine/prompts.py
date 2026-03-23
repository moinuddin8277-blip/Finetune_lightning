# =============================================================================
# prompts.py
# PowerBI Model Evaluation Framework
# All 10 benchmark prompts — structured with category, pillar mapping,
# expected keywords, and scoring hints
#
# CHANGE: P08 and P09 prompts now explicitly request the Power BI Visual JSON
# schema format with: name, visual, settings.data.roles, settings.data.grouping,
# settings.data.transformations, settings.display (title/axis/legend)
# =============================================================================

PROMPTS = [

    # =========================================================================
    # DAX PROMPTS (3)
    # =========================================================================

    {
        "id"       : "P01",
        "category" : "DAX",
        "pillar"   : "DAX",
        "title"    : "Time Intelligence — YoY Growth",
        "prompt"   : (
            "Write a DAX measure that calculates the Year-over-Year % growth "
            "for Sales Amount, handling blank values when prior year data "
            "doesn't exist."
        ),
        "expected_keywords": [
            "CALCULATE", "SAMEPERIODLASTYEAR", "DIVIDE", "BLANK",
            "Sales Amount", "VAR", "RETURN"
        ],
        "dax_functions": [
            "CALCULATE", "SAMEPERIODLASTYEAR", "DIVIDE", "BLANK"
        ],
        "context": (
            "The Sales table has a column [Sales Amount] of type Decimal. "
            "A Date table is marked as the date table with a [Date] column. "
            "The relationship between Sales[OrderDate] and Date[Date] is active. "
            "Time intelligence functions require a proper date table marked in the model."
        ),
    },

    {
        "id"       : "P02",
        "category" : "DAX",
        "pillar"   : "DAX",
        "title"    : "Row-Level Security Filter",
        "prompt"   : (
            "Write a DAX RLS filter expression for a table called 'Sales' "
            "where users should only see rows where the 'Region' column "
            "matches their email domain from USERPRINCIPALNAME()."
        ),
        "expected_keywords": [
            "USERPRINCIPALNAME", "Sales", "Region", "MID", "FIND",
            "LEN", "@"
        ],
        "dax_functions": [
            "USERPRINCIPALNAME", "MID", "FIND", "LEN", "RIGHT"
        ],
        "context": (
            "The Sales table has columns: [SalesID], [Region], [Amount], [UserEmail]. "
            "The Region column stores values like 'APAC', 'EMEA', 'US'. "
            "User email domain should be extracted from USERPRINCIPALNAME() "
            "using string functions. RLS filters are DAX boolean expressions "
            "applied at row level."
        ),
    },

    {
        "id"       : "P03",
        "category" : "DAX",
        "pillar"   : "DAX",
        "title"    : "Running Total Sales",
        "prompt"   : (
            "Create a DAX measure called 'Running Total Sales' that computes "
            "a cumulative sum of [Sales Amount] sorted by Date, resetting "
            "each year."
        ),
        "expected_keywords": [
            "CALCULATE", "SUM", "FILTER", "ALL", "DATESYTD",
            "Sales Amount", "Date", "Running Total Sales"
        ],
        "dax_functions": [
            "CALCULATE", "SUM", "FILTER", "ALL", "DATESYTD"
        ],
        "context": (
            "The Sales table has [Sales Amount] and [OrderDate] columns. "
            "The Date table has [Date] and [Year] columns and is marked as date table. "
            "Running totals that reset per year typically use DATESYTD() or a "
            "FILTER(ALL()) pattern comparing dates within the same year. "
            "The measure name must be exactly 'Running Total Sales'."
        ),
    },

    # =========================================================================
    # M-QUERY PROMPTS (2)
    # =========================================================================

    {
        "id"       : "P04",
        "category" : "M_QUERY",
        "pillar"   : "DAX",
        "title"    : "Unpivot Month Columns",
        "prompt"   : (
            "Write Power Query M code to unpivot all month columns "
            "(Jan, Feb, Mar ... Dec) into rows with two columns: 'Month' "
            "and 'Value', from a table called SalesData."
        ),
        "expected_keywords": [
            "let", "in", "SalesData", "Table.UnpivotOtherColumns",
            "Month", "Value", "Source"
        ],
        "dax_functions": [],
        "context": (
            "SalesData is a Power Query table with columns: "
            "ProductID, ProductName, Jan, Feb, Mar, Apr, May, Jun, "
            "Jul, Aug, Sep, Oct, Nov, Dec. "
            "The goal is to transform 12 month columns into two columns "
            "'Month' and 'Value' while keeping ProductID and ProductName. "
            "Use Table.UnpivotOtherColumns or Table.Unpivot."
        ),
    },

    {
        "id"       : "P05",
        "category" : "M_QUERY",
        "pillar"   : "DAX",
        "title"    : "REST API with Error Handling",
        "prompt"   : (
            "Write an M query function that connects to a REST API endpoint, "
            "parses the JSON response, and handles HTTP errors gracefully "
            "by returning an empty table."
        ),
        "expected_keywords": [
            "let", "in", "Web.Contents", "Json.Document",
            "try", "otherwise", "Table.FromRecords", "#table"
        ],
        "dax_functions": [],
        "context": (
            "Power Query M supports try...otherwise for error handling. "
            "Web.Contents() fetches data from a URL. "
            "Json.Document() parses the JSON response body. "
            "An empty table can be returned using #table() or Table.FromRecords({}). "
            "The function should accept a URL parameter and return a table."
        ),
    },

    # =========================================================================
    # SEMANTIC MODEL PROMPTS (2)
    # =========================================================================

    {
        "id"       : "P06",
        "category" : "SEMANTIC_MODEL",
        "pillar"   : "RAGAS",
        "title"    : "TMDL Relationship Definition",
        "prompt"   : (
            "Define a TMDL semantic model relationship between a 'Sales' "
            "fact table and a 'Date' dimension table using SalesDate as "
            "the foreign key. Include cardinality and cross-filter direction."
        ),
        "expected_keywords": [
            "relationship", "Sales", "Date", "SalesDate",
            "manyToOne", "single", "fromColumn", "toColumn"
        ],
        "dax_functions": [],
        "context": (
            "TMDL (Tabular Model Definition Language) is the text format for "
            "Power BI semantic models. A relationship block in TMDL looks like: "
            "relationship <name> { fromTable: Sales; fromColumn: SalesDate; "
            "toTable: Date; toColumn: Date; cardinality: manyToOne; "
            "crossFilteringBehavior: singleDirection }. "
            "Sales is a fact table, Date is a dimension. SalesDate is the FK."
        ),
    },

    {
        "id"       : "P07",
        "category" : "SEMANTIC_MODEL",
        "pillar"   : "RAGAS",
        "title"    : "Calculated Column — Order Size",
        "prompt"   : (
            "In a semantic model, write a calculated column in the Orders "
            "table that categorizes order size as 'Small' (<100), "
            "'Medium' (100-1000), or 'Large' (>1000) based on the "
            "OrderAmount column."
        ),
        "expected_keywords": [
            "SWITCH", "TRUE", "OrderAmount", "Small", "Medium", "Large",
            "100", "1000"
        ],
        "dax_functions": [
            "SWITCH", "TRUE"
        ],
        "context": (
            "The Orders table has columns: OrderID, CustomerID, OrderAmount, OrderDate. "
            "A calculated column is defined in DAX inside the semantic model. "
            "SWITCH(TRUE(), condition1, result1, condition2, result2, else) "
            "is the recommended pattern for multi-condition categorisation. "
            "The column should be named 'Order Size Category'."
        ),
    },

    # =========================================================================
    # VISUAL JSON PROMPTS (2)
    # CHANGE: Both P08 and P09 now explicitly request the full Visual JSON
    # schema with name / visual / settings.data / settings.display structure
    # =========================================================================

    {
        "id"       : "P08",
        "category" : "VISUAL_JSON",
        "pillar"   : "Visual",
        "title"    : "Conditional Formatting — Bar Chart",

        # ------------------------------------------------------------------
        # UPDATED PROMPT — asks for full schema with name/visual/settings
        # ------------------------------------------------------------------
        "prompt"   : (
            "Write a complete Power BI Visual JSON configuration for a bar chart "
            "that shows Sales by Region with conditional formatting: bars turn red "
            "if Sales < Target and green if Sales >= Target.\n\n"
            "Output ONLY valid JSON in exactly this schema structure:\n"
            "{\n"
            '  "name": "<visual name>",\n'
            '  "visual": "bar",\n'
            '  "settings": {\n'
            '    "data": {\n'
            '      "roles": {\n'
            '        "categories": [{ "displayName": "...", "description": "...", '
            '"isDate": false, "isCalculated": false }],\n'
            '        "values": [{ "displayName": "...", "description": "...", '
            '"isDate": false, "isCalculated": false }]\n'
            "      },\n"
            '      "grouping": { "groupingType": "sum" },\n'
            '      "transformations": [{ "type": "group", "groupBy": {"column": "..."}, '
            '"aggregations": [{"column": "...", "type": "sum"}] }]\n'
            "    },\n"
            '    "display": {\n'
            '      "title": { "visible": true, "text": "Sales by Region" },\n'
            '      "subtitle": { "visible": false },\n'
            '      "axis": {\n'
            '        "x": { "title": { "visible": true, "text": "Region" }, "scale": "categorical" },\n'
            '        "y": { "title": { "visible": true, "text": "Sales" }, "scale": "linear" }\n'
            "      },\n"
            '      "legend": { "visible": false },\n'
            '      "conditionalFormatting": {\n'
            '        "rules": [\n'
            '          { "condition": "Sales < Target", "color": "red" },\n'
            '          { "condition": "Sales >= Target", "color": "green" }\n'
            "        ]\n"
            "      }\n"
            "    }\n"
            "  }\n"
            "}"
        ),

        # Updated keywords to match the new schema structure
        "expected_keywords": [
            "name", "visual", "settings", "data", "roles",
            "categories", "values", "grouping", "transformations",
            "display", "title", "axis", "conditionalFormatting",
            "red", "green", "Sales", "Region"
        ],
        "dax_functions": [],

        "context": (
            "Power BI visual JSON must follow this exact top-level structure: "
            "{ name, visual, settings: { data: { roles, grouping, transformations }, "
            "display: { title, subtitle, axis, legend, conditionalFormatting } } }. "
            "The bar chart shows Sales (values role) grouped by Region (categories role). "
            "Conditional formatting rules: color=red when Sales < Target, "
            "color=green when Sales >= Target. "
            "groupingType is 'sum'. x-axis scale is 'categorical', y-axis is 'linear'."
        ),
    },

    {
        "id"       : "P09",
        "category" : "VISUAL_JSON",
        "pillar"   : "Visual",
        "title"    : "Tooltip Configuration — Table Visual",

        # ------------------------------------------------------------------
        # UPDATED PROMPT — asks for full schema with name/visual/settings
        # ------------------------------------------------------------------
        "prompt"   : (
            "Write a complete Power BI Visual JSON configuration for a table visual "
            "that shows Product Name, Sales Amount, and Profit Margin columns, "
            "with a custom tooltip displaying all three fields on row hover.\n\n"
            "Output ONLY valid JSON in exactly this schema structure:\n"
            "{\n"
            '  "name": "<visual name>",\n'
            '  "visual": "tableEx",\n'
            '  "settings": {\n'
            '    "data": {\n'
            '      "roles": {\n'
            '        "categories": [{ "displayName": "...", "description": "...", '
            '"isDate": false, "isCalculated": false }],\n'
            '        "values": [{ "displayName": "...", "description": "...", '
            '"isDate": false, "isCalculated": false }, ...]\n'
            "      },\n"
            '      "grouping": { "groupingType": "none" },\n'
            '      "transformations": []\n'
            "    },\n"
            '    "display": {\n'
            '      "title": { "visible": true, "text": "..." },\n'
            '      "subtitle": { "visible": false },\n'
            '      "axis": {\n'
            '        "x": { "title": { "visible": false, "text": "" }, "scale": "categorical" },\n'
            '        "y": { "title": { "visible": false, "text": "" }, "scale": "linear" }\n'
            "      },\n"
            '      "legend": { "visible": false },\n'
            '      "tooltips": {\n'
            '        "enabled": true,\n'
            '        "fields": [\n'
            '          { "displayName": "Product Name", "column": "Product[Product Name]" },\n'
            '          { "displayName": "Sales Amount", "column": "Sales[Sales Amount]" },\n'
            '          { "displayName": "Profit Margin", "column": "Sales[Profit Margin]" }\n'
            "        ]\n"
            "      }\n"
            "    }\n"
            "  }\n"
            "}"
        ),

        # Updated keywords to match the new schema structure
        "expected_keywords": [
            "name", "visual", "settings", "data", "roles",
            "categories", "values", "grouping", "transformations",
            "display", "title", "tooltips", "fields",
            "Product Name", "Sales Amount", "Profit Margin", "tableEx"
        ],
        "dax_functions": [],

        "context": (
            "Power BI visual JSON must follow this exact top-level structure: "
            "{ name, visual, settings: { data: { roles, grouping, transformations }, "
            "display: { title, subtitle, axis, legend, tooltips } } }. "
            "The table visual (type: tableEx) shows Product Name (categories role), "
            "Sales Amount and Profit Margin (values role). "
            "Tooltips section must list all three fields with their column references: "
            "Product[Product Name], Sales[Sales Amount], Sales[Profit Margin]. "
            "groupingType is 'none' for a table visual. transformations is empty array."
        ),
    },

    # =========================================================================
    # END-TO-END PROMPT (1)
    # =========================================================================

    {
        "id"       : "P10",
        "category" : "END_TO_END",
        "pillar"   : "ALL",
        "title"    : "SUMX Optimisation",
        "prompt"   : (
            "A Power BI report is slow because a DAX measure iterates over "
            "10 million rows using SUMX with nested RELATED() calls. "
            "Explain why this is slow and rewrite it using a more efficient "
            "pattern."
        ),
        "expected_keywords": [
            "SUMX", "RELATED", "row context", "context transition",
            "CALCULATE", "SUM", "relationship", "iterator",
            "column", "performance"
        ],
        "dax_functions": [
            "SUMX", "RELATED", "CALCULATE", "SUM"
        ],
        "context": (
            "The slow measure is: Slow Measure = SUMX(Sales, Sales[Qty] * RELATED(Products[Price])). "
            "This iterates 10M rows in Sales and for each row calls RELATED() to "
            "fetch Products[Price], causing a row-by-row lookup. "
            "The efficient pattern uses a calculated column or rewrites as: "
            "Fast Measure = SUMX(Sales, Sales[Qty] * Sales[Price]) "
            "where Price is pre-joined as a calculated column. "
            "Alternatively use SUM on a pre-computed Revenue column. "
            "Key concepts: iterator functions, row context, context transition, "
            "storage engine vs formula engine."
        ),
    },
]

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_all_prompts():
    return PROMPTS

def get_prompts_by_pillar(pillar: str):
    return [p for p in PROMPTS if p["pillar"] == pillar or p["pillar"] == "ALL"]

def get_prompts_by_category(category: str):
    return [p for p in PROMPTS if p["category"] == category]

def get_prompt_by_id(prompt_id: str):
    for p in PROMPTS:
        if p["id"] == prompt_id:
            return p
    return None

def get_prompt_ids():
    return [p["id"] for p in PROMPTS]

def get_prompt_titles():
    return {p["id"]: f"{p['id']} | {p['title']}" for p in PROMPTS}

CATEGORY_SUMMARY = {
    "DAX"           : {"count": 3, "prompt_ids": ["P01", "P02", "P03"]},
    "M_QUERY"       : {"count": 2, "prompt_ids": ["P04", "P05"]},
    "SEMANTIC_MODEL": {"count": 2, "prompt_ids": ["P06", "P07"]},
    "VISUAL_JSON"   : {"count": 2, "prompt_ids": ["P08", "P09"]},
    "END_TO_END"    : {"count": 1, "prompt_ids": ["P10"]},
}

PILLAR_TO_PROMPTS = {
    "DAX"   : ["P01", "P02", "P03", "P04", "P05"],
    "Visual": ["P08", "P09"],
    "RAGAS" : ["P06", "P07"],
    "ALL"   : ["P10"],
}