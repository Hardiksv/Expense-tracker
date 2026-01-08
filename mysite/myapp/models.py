# mysite/myapp/models.py
from django.db import models

class Expense(models.Model):
    CATEGORY_CHOICES = [
        ("FOOD", "Food"),
        ("PERSONAL","Personal"),
        ("RENT", "Rent"),
        ("TRAVEL", "Travel"),
        ("SHOPPING", "Shopping"),
        ("BILLS", "Bills"),
        ("OTHER", "Other"),
    ]

    description = models.CharField(max_length=255)
    amount = models.DecimalField(max_digits=10, decimal_places=2)
    date = models.DateField()
    category = models.CharField(max_length=20, choices=CATEGORY_CHOICES)

    def __str__(self):
        return f"{self.description} - {self.amount}"
