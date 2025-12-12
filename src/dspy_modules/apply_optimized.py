"""
Apply Optimized Prompts from DSPy to src/prompt/ files.

Mapping:
- v3_mutation_*.json     -> src/prompt/v3_skeleton.py: SQL_MUTATION_SYSTEM, SQL_MUTATION_TEMPLATE
- v3_score_target_*.json -> src/prompt/v3_skeleton.py: SQL_SCORE_AND_TARGET_PROMPT
- v2_elicit_*.json       -> src/prompt/v2_execution.py: SQL_ELICIT_SYSTEM, SQL_ELICIT_INSTRUCTIONS
- v2_aggregation_*.json  -> src/prompt/v2_execution.py: SQL_AGGREGATION_SYSTEM, SQL_AGGREGATION_INSTRUCTIONS
- v1_rsa_*.json          -> src/prompt/v1_rsa.py: RSA_SQL_SYSTEM, RSA_SQL_INSTRUCTIONS

Usage:
    # List available optimized files
    python -m src.dspy_modules.apply_optimized --list

    # Show contents of optimized JSON
    python -m src.dspy_modules.apply_optimized --show v3_mutation_bootstrap.json

    # Preview changes (dry-run)
    python -m src.dspy_modules.apply_optimized --preview v3

    # Apply to v3_skeleton.py
    python -m src.dspy_modules.apply_optimized --apply v3

    # Apply specific file
    python -m src.dspy_modules.apply_optimized --file v3_mutation_bootstrap.json --apply v3
"""

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple


# ============================================================
# Paths
# ============================================================
PROJECT_ROOT = Path(__file__).parent.parent.parent
OPTIMIZED_DIR = PROJECT_ROOT / "src" / "dspy_modules" / "optimized"
PROMPT_DIR = PROJECT_ROOT / "src" / "prompt"


# ============================================================
# Mapping: JSON file -> prompt file and variables
# ============================================================
MAPPING = {
    # V3 - v3_skeleton.py
    'v3_mutation': {
        'prompt_file': 'v3_skeleton.py',
        'variables': ['SQL_MUTATION_SYSTEM', 'SQL_MUTATION_TEMPLATE'],
        'description': 'V3 Mutation prompt for SQL improvement',
    },
    'v3_score_target': {
        'prompt_file': 'v3_skeleton.py',
        'variables': ['SQL_SCORE_AND_TARGET_PROMPT'],
        'description': 'V3 Score and Target selection prompt',
    },
    # V2 - v2_execution.py
    'v2_elicit': {
        'prompt_file': 'v2_execution.py',
        'variables': ['SQL_ELICIT_SYSTEM', 'SQL_ELICIT_INSTRUCTIONS'],
        'description': 'V2 Elicit prompt for initial SQL generation',
    },
    'v2_aggregation': {
        'prompt_file': 'v2_execution.py',
        'variables': ['SQL_AGGREGATION_SYSTEM', 'SQL_AGGREGATION_INSTRUCTIONS'],
        'description': 'V2 Aggregation prompt for SQL improvement',
    },
    # V1 - v1_rsa.py
    'v1_rsa': {
        'prompt_file': 'v1_rsa.py',
        'variables': ['RSA_SQL_SYSTEM', 'RSA_SQL_INSTRUCTIONS'],
        'description': 'V1 RSA aggregation prompt',
    },
}


# ============================================================
# Load and Parse Optimized JSON
# ============================================================

def load_optimized_json(json_path: Path) -> Dict[str, Any]:
    """Load optimized module from JSON file."""
    with open(json_path, 'r') as f:
        return json.load(f)


def get_module_type(filename: str) -> Optional[str]:
    """Get module type from filename (e.g., 'v3_mutation_bootstrap.json' -> 'v3_mutation')."""
    for module_type in MAPPING.keys():
        if filename.startswith(module_type):
            return module_type
    return None


def extract_from_dspy_state(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract useful information from DSPy module state.

    DSPy state structure varies by module type:
    - ChainOfThought: has 'generate' predictor
    - Predict: has direct signature

    Returns:
        Dict with:
        - instructions: Optimized system instruction from signature
        - demos: List of few-shot examples
        - field_descriptions: Updated field descriptions
    """
    result = {
        'instructions': None,
        'demos': [],
        'field_descriptions': {},
    }

    def extract_from_predictor(predictor_state: Dict) -> None:
        """Extract from a single predictor state."""
        # Get signature instructions
        if 'signature' in predictor_state:
            sig = predictor_state['signature']
            if isinstance(sig, str):
                # Try to parse signature string for instructions
                result['instructions'] = sig
            elif isinstance(sig, dict):
                if 'instructions' in sig:
                    result['instructions'] = sig['instructions']
                # Get field descriptions
                for field_name, field_info in sig.get('fields', {}).items():
                    if isinstance(field_info, dict) and 'desc' in field_info:
                        result['field_descriptions'][field_name] = field_info['desc']

        # Get demos
        demos = predictor_state.get('demos', [])
        for demo in demos:
            if isinstance(demo, dict):
                # Clean up demo
                clean_demo = {k: v for k, v in demo.items()
                             if k not in ('_store', '_input_keys', '_output_keys')}
                if clean_demo:
                    result['demos'].append(clean_demo)

    # Check for ChainOfThought (has 'generate' predictor)
    if 'generate' in state and isinstance(state['generate'], dict):
        extract_from_predictor(state['generate'])

    # Check for direct predictor state
    if 'signature' in state or 'demos' in state:
        extract_from_predictor(state)

    # Check for other nested predictors
    for key, value in state.items():
        if isinstance(value, dict) and ('signature' in value or 'demos' in value):
            extract_from_predictor(value)

    return result


# ============================================================
# Format for Prompt Files
# ============================================================

def format_demos_as_examples(demos: List[Dict], module_type: str) -> str:
    """Format demos as example text to append to prompt."""
    if not demos:
        return ""

    lines = ["\n\n## Optimized Examples (from DSPy)\n"]

    for i, demo in enumerate(demos[:5], 1):  # Max 5 examples
        lines.append(f"\n### Example {i}")

        if module_type.startswith('v3_mutation'):
            if 'question' in demo:
                q = str(demo['question'])[:300]
                lines.append(f"Question: {q}...")
            if 'previous_sql' in demo:
                lines.append(f"Previous SQL:\n```sql\n{demo['previous_sql']}\n```")
            if 'improved_sql' in demo:
                lines.append(f"Improved SQL:\n```sql\n{demo['improved_sql']}\n```")

        elif module_type.startswith('v3_score'):
            if 'sql' in demo:
                lines.append(f"SQL:\n```sql\n{demo['sql']}\n```")
            for key in ['syntax_score', 'schema_score', 'logic_score',
                       'completeness_score', 'confidence']:
                if key in demo:
                    lines.append(f"{key.upper().replace('_', ' ')}: {demo[key]}")
            if 'target' in demo:
                lines.append(f"TARGET: {demo['target']}")

        elif module_type.startswith('v2_elicit'):
            if 'question' in demo:
                q = str(demo['question'])[:300]
                lines.append(f"Question: {q}...")
            if 'sql' in demo:
                lines.append(f"SQL:\n```sql\n{demo['sql']}\n```")

        elif module_type.startswith('v2_aggregation'):
            if 'improved_sql' in demo:
                lines.append(f"Improved SQL:\n```sql\n{demo['improved_sql']}\n```")

        elif module_type.startswith('v1_rsa'):
            if 'aggregated_sql' in demo:
                lines.append(f"Aggregated SQL:\n```sql\n{demo['aggregated_sql']}\n```")

    return "\n".join(lines)


def generate_updates(
    extracted: Dict[str, Any],
    module_type: str
) -> Dict[str, str]:
    """
    Generate variable updates for prompt file.

    Returns dict of variable_name -> new_value
    """
    updates = {}
    mapping_info = MAPPING.get(module_type, {})

    # Get original instructions from signature
    if extracted['instructions']:
        # The first variable in the list is typically the SYSTEM prompt
        variables = mapping_info.get('variables', [])
        if variables:
            updates[variables[0]] = extracted['instructions']

    # Format demos as additional examples
    if extracted['demos']:
        examples_str = format_demos_as_examples(extracted['demos'], module_type)
        if examples_str:
            # Add as a new variable for few-shot examples
            updates[f'DSPY_OPTIMIZED_EXAMPLES_{module_type.upper()}'] = examples_str

    return updates


# ============================================================
# Apply to Prompt File
# ============================================================

def update_prompt_file(
    prompt_file: Path,
    updates: Dict[str, str],
    backup: bool = True
) -> Tuple[bool, List[str]]:
    """
    Update a prompt file with optimized content.

    Returns:
        (success, list of updated variables)
    """
    if not prompt_file.exists():
        print(f"Error: {prompt_file} not found")
        return False, []

    content = prompt_file.read_text()
    original_content = content
    updated_vars = []

    for var_name, new_value in updates.items():
        # Escape special characters
        escaped_value = new_value.replace('\\', '\\\\')

        # Pattern to match multi-line string variable
        # VAR = """...""" or VAR = '''...''' or VAR = (...) for tuples
        pattern = rf'({var_name}\s*=\s*)("""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|\([^)]*\))'

        if re.search(pattern, content):
            # Replace existing variable
            replacement = f'\\1"""{escaped_value}"""'
            content = re.sub(pattern, replacement, content, count=1)
            updated_vars.append(f"Updated: {var_name}")
        else:
            # Add new variable at end of file
            content += f'\n\n# OPTIMIZED BY DSPY ({datetime.now().strftime("%Y-%m-%d %H:%M")})\n'
            content += f'{var_name} = """{escaped_value}"""\n'
            updated_vars.append(f"Added: {var_name}")

    if content != original_content:
        if backup:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = prompt_file.with_suffix(f'.py.backup_{timestamp}')
            with open(backup_path, 'w') as f:
                f.write(original_content)
            updated_vars.append(f"Backup: {backup_path.name}")

        with open(prompt_file, 'w') as f:
            f.write(content)
        return True, updated_vars

    return False, []


# ============================================================
# Main Functions
# ============================================================

def list_optimized():
    """List available optimized files with their mappings."""
    print(f"\n{'='*70}")
    print("Available Optimized Files")
    print('='*70)

    if not OPTIMIZED_DIR.exists():
        print("\nNo optimized directory found.")
        print("Run optimization first:")
        print("  python -m src.dspy_modules.optimize -v v3 -c all")
        return

    files = sorted(OPTIMIZED_DIR.glob("*.json"))
    if not files:
        print("\nNo optimized JSON files found.")
        return

    print(f"\nDirectory: {OPTIMIZED_DIR}\n")

    for f in files:
        module_type = get_module_type(f.name)
        mapping_info = MAPPING.get(module_type, {})

        size = f.stat().st_size
        mtime = datetime.fromtimestamp(f.stat().st_mtime)

        print(f"  {f.name}")
        print(f"    Size: {size:,} bytes | Modified: {mtime:%Y-%m-%d %H:%M}")
        if mapping_info:
            print(f"    -> {mapping_info['prompt_file']}: {', '.join(mapping_info['variables'])}")
        print()


def show_optimized(json_path: Path):
    """Display contents of optimized JSON file."""
    print(f"\n{'='*70}")
    print(f"Optimized Module: {json_path.name}")
    print('='*70)

    module_type = get_module_type(json_path.name)
    mapping_info = MAPPING.get(module_type, {})

    print(f"\nModule Type: {module_type}")
    if mapping_info:
        print(f"Target File: {mapping_info['prompt_file']}")
        print(f"Variables: {', '.join(mapping_info['variables'])}")
        print(f"Description: {mapping_info['description']}")

    state = load_optimized_json(json_path)
    extracted = extract_from_dspy_state(state)

    print(f"\n{'─'*70}")
    print("Extracted Content")
    print('─'*70)

    print("\n## Instructions (System Prompt)")
    if extracted['instructions']:
        instr = extracted['instructions']
        print(instr[:500])
        if len(instr) > 500:
            print(f"... ({len(instr)} chars total)")
    else:
        print("(none - will use DSPy signature docstring)")

    print(f"\n## Few-Shot Demos: {len(extracted['demos'])}")
    for i, demo in enumerate(extracted['demos'][:3], 1):
        print(f"\n  Demo {i}:")
        for k, v in list(demo.items())[:4]:
            v_str = str(v)[:80]
            print(f"    {k}: {v_str}{'...' if len(str(v)) > 80 else ''}")

    print(f"\n## Field Descriptions: {len(extracted['field_descriptions'])}")
    for field, desc in list(extracted['field_descriptions'].items())[:5]:
        print(f"  {field}: {desc[:60]}...")

    print(f"\n## Raw State Keys: {list(state.keys())}")


def preview_changes(version: str, specific_file: Optional[Path] = None):
    """Preview what changes would be made."""
    print(f"\n{'='*70}")
    print(f"Preview Changes for Version: {version}")
    print('='*70)

    # Get files to process
    if specific_file:
        files = [specific_file]
    else:
        files = sorted(OPTIMIZED_DIR.glob(f"{version}*.json"))

    if not files:
        print(f"\nNo optimized files found for {version}")
        return

    for json_file in files:
        module_type = get_module_type(json_file.name)
        mapping_info = MAPPING.get(module_type, {})

        print(f"\n{'─'*70}")
        print(f"File: {json_file.name}")
        print(f"Target: {mapping_info.get('prompt_file', 'unknown')}")
        print('─'*70)

        state = load_optimized_json(json_file)
        extracted = extract_from_dspy_state(state)
        updates = generate_updates(extracted, module_type)

        if updates:
            for var_name, new_value in updates.items():
                preview = new_value[:300] if len(new_value) > 300 else new_value
                print(f"\n  {var_name}:")
                for line in preview.split('\n')[:10]:
                    print(f"    {line}")
                if len(new_value) > 300:
                    print(f"    ... ({len(new_value)} chars total)")
        else:
            print("  No updates extracted")


def apply_changes(version: str, specific_file: Optional[Path] = None, backup: bool = True):
    """Apply optimized prompts to target files."""
    print(f"\n{'='*70}")
    print(f"Applying Optimizations for Version: {version}")
    print('='*70)

    # Get files to process
    if specific_file:
        files = [specific_file]
    else:
        files = sorted(OPTIMIZED_DIR.glob(f"{version}*.json"))

    if not files:
        print(f"\nNo optimized files found for {version}")
        return

    # Group by target file
    by_target: Dict[str, List[Tuple[Path, str, Dict]]] = {}

    for json_file in files:
        module_type = get_module_type(json_file.name)
        mapping_info = MAPPING.get(module_type, {})
        target_file = mapping_info.get('prompt_file')

        if not target_file:
            print(f"  Warning: Unknown module type for {json_file.name}")
            continue

        state = load_optimized_json(json_file)
        extracted = extract_from_dspy_state(state)
        updates = generate_updates(extracted, module_type)

        if target_file not in by_target:
            by_target[target_file] = []
        by_target[target_file].append((json_file, module_type, updates))

    # Apply to each target file
    for target_filename, file_updates in by_target.items():
        target_path = PROMPT_DIR / target_filename
        print(f"\n{'─'*70}")
        print(f"Target: {target_path}")
        print('─'*70)

        # Merge all updates for this file
        all_updates = {}
        for json_file, module_type, updates in file_updates:
            print(f"  From: {json_file.name}")
            all_updates.update(updates)

        if all_updates:
            success, messages = update_prompt_file(target_path, all_updates, backup=backup)
            for msg in messages:
                print(f"    {msg}")
            if success:
                print(f"  ✓ Successfully updated")
            else:
                print(f"  ✗ No changes made")
        else:
            print("  No updates to apply")


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Apply DSPy optimized prompts to src/prompt/ files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument('--list', '-l', action='store_true',
                       help='List available optimized files')
    parser.add_argument('--show', '-s', type=str, metavar='FILE',
                       help='Show contents of optimized JSON file')
    parser.add_argument('--preview', '-p', type=str, metavar='VERSION',
                       choices=['v1', 'v2', 'v3'],
                       help='Preview changes for version (v1/v2/v3)')
    parser.add_argument('--apply', '-a', type=str, metavar='VERSION',
                       choices=['v1', 'v2', 'v3'],
                       help='Apply optimizations for version')
    parser.add_argument('--file', '-f', type=str, metavar='JSON_FILE',
                       help='Specific optimized JSON file to use')
    parser.add_argument('--no-backup', action='store_true',
                       help='Do not create backup when applying')

    args = parser.parse_args()

    # List files
    if args.list:
        list_optimized()
        return

    # Show specific file
    if args.show:
        json_path = OPTIMIZED_DIR / args.show
        if not json_path.exists():
            json_path = Path(args.show)
        if not json_path.exists():
            print(f"Error: File not found: {args.show}")
            sys.exit(1)
        show_optimized(json_path)
        return

    # Get specific file if provided
    specific_file = None
    if args.file:
        specific_file = OPTIMIZED_DIR / args.file
        if not specific_file.exists():
            specific_file = Path(args.file)
        if not specific_file.exists():
            print(f"Error: File not found: {args.file}")
            sys.exit(1)

    # Preview
    if args.preview:
        preview_changes(args.preview, specific_file)
        return

    # Apply
    if args.apply:
        apply_changes(args.apply, specific_file, backup=not args.no_backup)
        return

    # Default: show help and list
    parser.print_help()
    print("\n" + "─"*70)
    list_optimized()


if __name__ == '__main__':
    main()
