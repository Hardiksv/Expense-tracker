from django import forms
from .models import Expense


class ExpenseForm(forms.ModelForm):
    # yaha hum date ko proper <input type="date"> bana rahe hain
    date = forms.DateField(
        widget=forms.DateInput(attrs={'type': 'date'}),
        input_formats=['%Y-%m-%d'],
    )

    class Meta:
        model = Expense
        fields = ['description', 'amount', 'date', 'category']
