from django.shortcuts import render, redirect
from .forms import ExpenseForm
from .models import Expense
import datetime
from django.db.models import Sum
from .ml.expense_forecast_service import predict_next_month_total
from .ml.expense_classifier_service import predict_category

def index(request):
    suggested_category = None  # ML suggestion yahan store hoga

    if request.method == 'POST':
        action = request.POST.get('action')  # "suggest", "save" ya Nones
        expense_form = ExpenseForm(request.POST)

        if expense_form.is_valid():
            # Pehle object banao (abhi DB me save nahi)
            expense_obj = expense_form.save(commit=False)

            if action == 'suggest':
                # 👉 Sirf suggestion chahiye, save nahi karna
                if not expense_obj.category or expense_obj.category == "OTHER":
                    try:
                        suggested_category = predict_category(
                            description=expense_obj.description,
                            amount=float(expense_obj.amount),
                            expense_date=expense_obj.date,
                        )
                    except Exception as e:
                        print("Prediction error:", e)
                        suggested_category = None
                else:
                    suggested_category = expense_obj.category

                # Form ko suggestion ke saath wapas dikhao
                cleaned = expense_form.cleaned_data
                if suggested_category:
                    cleaned["category"] = suggested_category
                expense_form = ExpenseForm(initial=cleaned)

            else:
                # 👉 YE BRANCH hamesha chalegi jab:
                # - action == 'save'
                # - ya action POST me aaya hi nahi (None)
                if not expense_obj.category or expense_obj.category == "OTHER":
                    try:
                        suggested_category = predict_category(
                            description=expense_obj.description,
                            amount=float(expense_obj.amount),
                            expense_date=expense_obj.date,
                        )
                        expense_obj.category = suggested_category
                    except Exception as e:
                        print("Prediction error (save):", e)

                expense_obj.save()
                # Save ke baad empty form
                expense_form = ExpenseForm()
        else:
            # Debug ke liye (agar kuch galat ho)
            print("FORM ERRORS:", expense_form.errors)

    else:
        expense_form = ExpenseForm()

    # ---- analytics same as before ----
    expenses = Expense.objects.all()
    total_expenses = expenses.aggregate(Sum('amount'))

    last_year = datetime.date.today() - datetime.timedelta(days=365)
    yearly_sum = Expense.objects.filter(date__gt=last_year).aggregate(Sum('amount'))

    last_month = datetime.date.today() - datetime.timedelta(days=30)
    monthly_sum = Expense.objects.filter(date__gt=last_month).aggregate(Sum('amount'))

    last_week = datetime.date.today() - datetime.timedelta(days=7)
    weekly_sum = Expense.objects.filter(date__gt=last_week).aggregate(Sum('amount'))

    daily_sums = Expense.objects.values('date').order_by('date').annotate(sum=Sum('amount'))
    categorical_sums = Expense.objects.values('category').order_by('category').annotate(sum=Sum('amount'))

    forecast = None
    try:
        forecast = predict_next_month_total()
    except Exception as e:
        print("Forecast error:", e)

    return render(request, 'myapp/index.html', {
        'expense_form': expense_form,
        'expenses': expenses,
        'total_expenses': total_expenses,
        'yearly_sum': yearly_sum,
        'monthly_sum': monthly_sum,
        'weekly_sum': weekly_sum,
        'daily_sums': daily_sums,
        'categorical_sums': categorical_sums,
        'suggested_category': suggested_category,
        'forecast': forecast,
    })





def edit(request, id):
    expense = Expense.objects.get(id=id)

    if request.method == 'POST':
        expense_form = ExpenseForm(request.POST, instance=expense)
        if expense_form.is_valid():
            expense_form.save()
            return redirect('index')
    else:
        expense_form = ExpenseForm(instance=expense)

    return render(request, 'myapp/edit.html', {'expense_form': expense_form})


def delete(request,id):
    if request.method == 'POST' and 'delete' in request.POST:
        expense = Expense.objects.get(id=id)
        expense.delete()
    return redirect('index')