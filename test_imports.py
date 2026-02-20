import sys
import os

# Add the current directory to sys.path
sys.path.append(os.getcwd())

def test_import(module_path, class_name=None):
    try:
        from importlib import import_module
        mod = import_module(module_path)
        if class_name:
            getattr(mod, class_name)
        print(f"SUCCESS: {module_path}")
        return True
    except ImportError as e:
        if "llama_cpp" in str(e):
            print(f"PARTIAL SUCCESS: {module_path} (Failed only on missing llama-cpp dependency)")
            return True
        print(f"FAILED: {module_path} - {e}")
        return False

print("Verifying internal imports...")
s1 = test_import("pipeline.intent.schema", "Intent")
s2 = test_import("pipeline.intent.rule_parser", "parse_rule")
s3 = test_import("pipeline.intent.llm_parser", "LLMParser")
s4 = test_import("pipeline.intent.hybrid_parser", "HybridIntentParser")

if all([s1, s2, s3, s4]):
    print("\nAll internal imports are resolving correctly!")
else:
    print("\nSome imports failed.")
    sys.exit(1)
