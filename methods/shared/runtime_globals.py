"""
Runtime globals for dynamic variable storage during simulation execution.

For static constants and paths, use config.globals instead.
"""
from typing import Any, List

class _VariablesNamespace:
    """Namespace for global variables."""
    
    _namespace: str
    _variables: dict[str, Any]
    
    def __init__(self, namespace: str, variables: dict[str, Any] = None):
        self._namespace = namespace
        if variables is not None:
            self._variables = variables
        else:
            self._variables: dict[str, Any] = {}

_variable_namespaces: dict[str, _VariablesNamespace] = {}

def set_variable(key: str, value: Any, namespace: str = "default") -> None:
    """
    Set variable in a given namespace.
    
    Creates the namespace if it does not exist.
    """
    if namespace not in _variable_namespaces:
        _variable_namespaces[namespace] = _VariablesNamespace(namespace)
    _variable_namespaces[namespace]._variables[key] = value

def get_variable(
    key: str,
    error_if_missing: bool = True,
    create_if_missing: Any = None,
    namespace: str = "default",
) -> Any:
    """
    Get variable by key in a given namespace, optionally create if missing.

    - If create_if_missing is not None: never KeyError; creates with that value if missing.
    - If create_if_missing is None and error_if_missing is False: returns None if missing.
    - If create_if_missing is None and error_if_missing is True: raises KeyError if missing.
    """
    if namespace not in _variable_namespaces:
        if create_if_missing is None and error_if_missing:
            raise KeyError(f"Variable '{key}' not found under namespace '{namespace}'.")
        elif create_if_missing is not None:
            _variable_namespaces[namespace] = _VariablesNamespace(namespace)
        else:
            return None
    variables = _variable_namespaces[namespace]._variables
    
    if key not in variables:
        if (create_if_missing is None) and error_if_missing:
            raise KeyError(f"Variable '{key}' not found in CalculationGlobals.")
        if create_if_missing is not None:
            variables[key] = create_if_missing
        else:
            return None
    return variables[key]

def clear(namespace: str = "default") -> None:
    """Remove all stored variables in a given namespace and remove the namespace, if it exists."""
    if namespace in _variable_namespaces:
        _variable_namespaces[namespace]._variables.clear()
        del _variable_namespaces[namespace]

def clear_all() -> None:
    """Remove all stored variables in all namespaces."""
    for namespace in list(_variable_namespaces.keys()):
        clear(namespace)