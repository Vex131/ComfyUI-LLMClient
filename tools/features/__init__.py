from .workflow import DEFINITION as _workflow
from .search_assets import DEFINITION as _search_assets
from .list_assets import DEFINITION as _list_assets
from .asset_details import DEFINITION as _asset_details
from .documents import DEFINITION as _documents
from .web_fetch import DEFINITION as _web_fetch
from .web_search import DEFINITION as _web_search
from .discovery import DEFINITIONS as _discovery

DEFINITIONS = (
    _workflow, 
    _documents, 
    _search_assets, 
    _list_assets, 
    _asset_details, 
    _web_fetch, 
    _web_search,) + _discovery
regular_names = tuple(d.name for d in DEFINITIONS if not d.discovery)
discovery_names = tuple(d.name for d in DEFINITIONS if d.discovery)
