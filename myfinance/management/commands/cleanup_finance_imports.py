from django.core.management.base import BaseCommand

from myfinance.statement_files import expire_files


class Command(BaseCommand):
    help = "Remove expired MyFinance statement files, preserving structured review and ledger records."

    def handle(self, *args, **options):
        expire_files()
