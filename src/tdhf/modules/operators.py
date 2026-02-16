class Operator:
  def __init__(self, mo_matrix=None, ao_matrix=None):
    if mo_matrix is None and ao_matrix is None:
      raise ValueError("Either mo_matrix or ao_matrix must be provided.")
    self.mo_matrix = mo_matrix
    self.ao_matrix = ao_matrix

class DipoleOperator:
  """Operator that also has an init value attribute"""

  def __init__(self, operator: Operator, init_values: list[float] = None):
    self.operator = operator
    self.init_values = init_values
"""   def __init__(self, mo_matrix=None, ao_matrix=None, init_value=None):
    super().__init__(mo_matrix=mo_matrix, ao_matrix=ao_matrix)
    self.init_value = init_value """

