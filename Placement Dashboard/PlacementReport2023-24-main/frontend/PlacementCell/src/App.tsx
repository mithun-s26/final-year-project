import React, { useState, useMemo, useEffect } from 'react';
import {
    BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
    LineChart, Line, PieChart, Pie, Cell, Legend
} from 'recharts';
import { parseExcel } from './utils/excelParser';
import {
    calculateKPIs,
    processDateTrends,
    aggregateBranchStats,
    aggregateCompanyStats,
    getCompanyBranchBreakdown,
    type PlacementRecord,
} from './utils/dataProcessor';
import './styles/index.css';

// Branch colors for charts
const BRANCH_COLORS: Record<string, string> = {
    'CSE': '#2563eb',
    'ECE': '#3b82f6',
    'IT': '#f59e0b',
    'MECH': '#7c3aed',
    'EEE': '#ec4899',
    'AI & DS': '#a855f7',
    'CHE': '#eab308',
    'CIVIL': '#ef4444',
    'AUTO': '#059669',
    'BIO': '#10b981',
    'MAR': '#06b6d4',
};

const BRANCH_COLOR_ARRAY = Object.values(BRANCH_COLORS);

function App() {
    const [data, setData] = useState<PlacementRecord[]>([]);
    const [selectedBranch, setSelectedBranch] = useState<string | null>(null);
    const [selectedCompany, setSelectedCompany] = useState<string | null>(null);

    useEffect(() => {
        const loadDefaultData = async () => {
            try {
                const response = await fetch('/data/2023_2024.xlsx');
                const blob = await response.blob();
                const file = new File([blob], '2023_2024.xlsx');
                const parsedData = await parseExcel(file);
                setData(parsedData);
            } catch (error) {
                console.error('Error loading default data:', error);
            }
        };
        loadDefaultData();
    }, []);

    const filteredData = useMemo(() => {
        if (data.length <= 1) return data;
        return data.filter((record, idx) => {
            if (idx === 0) return true;
            if (selectedBranch && selectedCompany) {
                const branchIdx = ['AI & DS', 'CSE', 'IT', 'ECE', 'EEE', 'MECH', 'AUTO', 'CIVIL', 'BIO', 'CHE', 'MAR'].indexOf(selectedBranch);
                const colKey = branchIdx === 0 ? 'Final Selection Count' : `__EMPTY${branchIdx === 1 ? '' : '_' + (branchIdx - 1)}`;
                const val = record[colKey];
                return record['Name of the Company'] === selectedCompany && val && val !== 'NA' && val !== 0;
            }
            if (selectedBranch) {
                const branchIdx = ['AI & DS', 'CSE', 'IT', 'ECE', 'EEE', 'MECH', 'AUTO', 'CIVIL', 'BIO', 'CHE', 'MAR'].indexOf(selectedBranch);
                const colKey = branchIdx === 0 ? 'Final Selection Count' : `__EMPTY${branchIdx === 1 ? '' : '_' + (branchIdx - 1)}`;
                const val = record[colKey];
                return val && val !== 'NA' && val !== 0;
            }
            if (selectedCompany) {
                return record['Name of the Company'] === selectedCompany;
            }
            return true;
        });
    }, [data, selectedBranch, selectedCompany]);

    const kpis = useMemo(() => calculateKPIs(filteredData), [filteredData]);
    const dateTrends = useMemo(() => processDateTrends(filteredData), [filteredData]);
    const branchStats = useMemo(() => aggregateBranchStats(filteredData), [filteredData]);
    const companyStats = useMemo(() => aggregateCompanyStats(filteredData), [filteredData]);
    const companyBranchBreakdown = useMemo(() => getCompanyBranchBreakdown(filteredData), [filteredData]);

    const formatDateForChart = (dateStr: string): string => {
        try {
            const date = new Date(dateStr);
            return date.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
        } catch {
            return dateStr;
        }
    };

    const allBranches = useMemo(() => {
        const branches = new Set<string>();
        companyBranchBreakdown.forEach(item => {
            Object.keys(item.branches).forEach(branch => branches.add(branch));
        });
        return Array.from(branches);
    }, [companyBranchBreakdown]);

    // Custom Legend Component for Pie Chart
    const CustomPieLegend = () => (
        <div style={{
            display: 'flex',
            flexWrap: 'wrap',
            justifyContent: 'center',
            gap: '20px',
            paddingTop: '20px',
            fontSize: '13px',
            fontWeight: 600,
            width: '100%'
        }}>
            {branchStats.map((entry, index) => (
                <div key={entry.branch} style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                    <div style={{
                        width: '14px',
                        height: '14px',
                        borderRadius: '50%',
                        backgroundColor: BRANCH_COLORS[entry.branch] || BRANCH_COLOR_ARRAY[index % BRANCH_COLOR_ARRAY.length]
                    }}></div>
                    <span style={{ color: '#1e293b', fontSize: '13px', fontWeight: 600 }}>{entry.branch}</span>
                </div>
            ))}
        </div>
    );

    return (
        <div className="dashboard-container-intuitive">
            {/* Header */}
            <header className="dashboard-header">
                <img src="/svcelogo.png" alt="SVCE Logo" style={{ height: '60px', width: 'auto', objectFit: 'contain' }} />
                <div style={{ display: 'flex', flexDirection: 'column', gap: '4px', flex: 1, alignItems: 'center' }}>
                    <h1 className="dashboard-title">Placement Dashboard</h1>
                    <p className="dashboard-subtitle">
                        Academic Year 2025-26
                        {selectedBranch && ` • ${selectedBranch}`}
                        {selectedCompany && ` • ${selectedCompany}`}
                    </p>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
                    {(selectedBranch || selectedCompany) && (
                        <button onClick={() => { setSelectedBranch(null); setSelectedCompany(null); }} className="import-btn-intuitive">
                            Clear Filters
                        </button>
                    )}
                    {/* User Login Icon */}
                    <div style={{
                        display: 'flex',
                        flexDirection: 'column',
                        alignItems: 'center',
                        gap: '4px',
                        cursor: 'pointer',
                        padding: '12px',
                        borderRadius: '8px',
                        transition: 'all 0.2s',
                        backgroundColor: '#f0f9ff',
                        border: '1px solid #e0f2fe',
                    }}
                    onMouseEnter={(e) => {
                        e.currentTarget.style.backgroundColor = '#e0f2fe';
                        e.currentTarget.style.boxShadow = '0 2px 8px rgba(2, 132, 199, 0.15)';
                    }}
                    onMouseLeave={(e) => {
                        e.currentTarget.style.backgroundColor = '#f0f9ff';
                        e.currentTarget.style.boxShadow = 'none';
                    }}>
                        <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#0284c7" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                            <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"></path>
                            <circle cx="12" cy="7" r="4"></circle>
                        </svg>
                        <span style={{ fontSize: '10px', color: '#0284c7', fontWeight: 600 }}>Logout</span>
                    </div>
                </div>
            </header>

            {/* Weekly Assessment Section with Announcement */}
            <section style={{ padding: '16px 20px', backgroundColor: '#ffffff', borderBottom: '1px solid #e2e8f0' }}>
                <div style={{ 
                    display: 'flex', 
                    alignItems: 'center', 
                    gap: '12px',
                    maxWidth: '100%',
                    margin: '0 auto'
                }}>
                    <span style={{
                        fontSize: '14px',
                        fontWeight: 600,
                        color: '#1e293b',
                        whiteSpace: 'nowrap'
                    }}>
                        📋 Weekly Assessment:
                    </span>
                    <a
                        href="http://127.0.0.1:5001"
                        target="_blank"
                        rel="noopener noreferrer"
                        style={{
                            padding: '8px 16px',
                            backgroundColor: '#0284c7',
                            color: 'white',
                            borderRadius: '6px',
                            textDecoration: 'none',
                            fontSize: '13px',
                            fontWeight: 600,
                            transition: 'all 0.2s',
                            cursor: 'pointer',
                            display: 'inline-block',
                            whiteSpace: 'nowrap'
                        }}
                        onMouseEnter={(e) => {
                            e.currentTarget.style.backgroundColor = '#0369a1';
                            e.currentTarget.style.boxShadow = '0 2px 8px rgba(2, 132, 199, 0.25)';
                        }}
                        onMouseLeave={(e) => {
                            e.currentTarget.style.backgroundColor = '#0284c7';
                            e.currentTarget.style.boxShadow = 'none';
                        }}
                    >
                        Take Assessment
                    </a>
                    
                    {/* Announcement Marquee */}
                    <div style={{
                        flex: 1,
                        overflow: 'hidden',
                        marginLeft: '16px'
                    }}>
                        <div style={{
                            display: 'flex',
                            alignItems: 'center',
                            whiteSpace: 'nowrap',
                            animation: 'scroll 30s linear infinite',
                            paddingLeft: '12px'
                        }}>
                            <span style={{
                                fontSize: '14px',
                                fontWeight: 600,
                                color: '#92400e',
                                display: 'flex',
                                alignItems: 'center',
                                gap: '8px'
                            }}>
                                ⏰ Warning: Test link will expire in 1 hour! Please complete your assessment soon.
                            </span>
                        </div>
                        <style>{`
                            @keyframes scroll {
                                0% {
                                    transform: translateX(100%);
                                }
                                100% {
                                    transform: translateX(-100%);
                                }
                            }
                        `}</style>
                    </div>
                </div>
            </section>

            <section className="kpi-strip">
                <div className="kpi-card">
                    <div className="kpi-label">Count of Company</div>
                    <div className="kpi-value-large">{kpis.totalCompanies}</div>
                </div>
                <div className="kpi-card">
                    <div className="kpi-label">Sum of Selection count</div>
                    <div className="kpi-value-large">{kpis.totalSelections.toLocaleString()}</div>
                </div>
                <div className="kpi-card">
                    <div className="kpi-label">Average of CTC (LPA)</div>
                    <div className="kpi-value-large">{kpis.averageCTC.toFixed(2)}</div>
                </div>
                <div className="kpi-card">
                    <div className="kpi-label">Max of CTC (LPA)</div>
                    <div className="kpi-value-large">{kpis.highestCTC.toFixed(2)}</div>
                </div>
            </section>

            {/* Main Line Chart */}
            <section className="chart-section-main">
                <div className="chart-card-full">
                    <h3 className="chart-title">Placement Trend - Selections Over Time</h3>
                    <ResponsiveContainer width="100%" height={380}>
                        <LineChart data={dateTrends} margin={{ top: 20, right: 40, left: 20, bottom: 20 }}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                            <XAxis 
                                dataKey="date" 
                                tick={{ fontSize: 11, fill: '#6b7280', fontWeight: 500 }}
                                tickFormatter={(value) => {
                                    try {
                                        const date = new Date(value);
                                        return date.toLocaleDateString('en-US', { month: 'short', year: 'numeric' });
                                    } catch {
                                        return value;
                                    }
                                }}
                            />
                            <YAxis 
                                tick={{ fontSize: 11, fill: '#6b7280' }}
                                label={{ value: 'Number of Selections', angle: -90, position: 'insideLeft', style: { fill: '#6b7280', fontSize: 12 } }}
                            />
                            <Tooltip 
                                contentStyle={{ 
                                    backgroundColor: '#ffffff', 
                                    border: '1px solid #e5e7eb',
                                    borderRadius: '4px',
                                    boxShadow: '0 4px 6px rgba(0,0,0,0.1)',
                                    fontSize: '13px'
                                }}
                                labelFormatter={(value) => formatDateForChart(value)}
                                formatter={(value: number) => [`${value} selections`, 'Total']}
                            />
                            <Line 
                                type="monotone" 
                                dataKey="selections" 
                                stroke="#0ea5e9" 
                                strokeWidth={3}
                                dot={{ r: 4, fill: '#0ea5e9' }}
                                activeDot={{ r: 6, fill: '#0284c7' }}
                            />
                        </LineChart>
                    </ResponsiveContainer>
                </div>
            </section>

            {/* Secondary Charts Row */}
            <section className="charts-row">
                {/* Pie Chart - Branch Distribution */}
                <div className="chart-card">
                    <h3 className="chart-title">Selection Count by Department</h3>
                    <ResponsiveContainer width="100%" height={400}>
                        <PieChart>
                            <Pie
                                data={branchStats}
                                cx="50%"
                                cy="48%"
                                labelLine={false}
                                label={({ branch, percentage }) => `${branch}`}
                                outerRadius={110}
                                innerRadius={50}
                                fill="#8884d8"
                                dataKey="selections"
                                onClick={(data: any) => setSelectedBranch(data?.branch)}
                                style={{ cursor: 'pointer' }}
                            >
                                {branchStats.map((entry, index) => (
                                    <Cell 
                                        key={`cell-${index}`} 
                                        fill={BRANCH_COLORS[entry.branch] || BRANCH_COLOR_ARRAY[index % BRANCH_COLOR_ARRAY.length]} 
                                    />
                                ))}
                            </Pie>
                            <Tooltip 
                                contentStyle={{ 
                                    backgroundColor: '#ffffff', 
                                    border: '1px solid #e5e7eb',
                                    borderRadius: '4px',
                                    fontSize: '13px',
                                    boxShadow: '0 4px 6px rgba(0,0,0,0.1)'
                                }}
                                formatter={(value: number, name: string, props: any) => {
                                    const payload = props?.payload;
                                    return [
                                        `${value} selections`,
                                        `${payload?.branch || 'Department'} (${payload?.percentage || 0}%)`
                                    ];
                                }}
                            />
                            <Legend content={<CustomPieLegend />} wrapperStyle={{ position: 'relative', width: '100%', paddingTop: '10px' }} />
                        </PieChart>
                    </ResponsiveContainer>
                </div>

                {/* Horizontal Bar Chart - Company Distribution */}
                <div className="chart-card">
                    <h3 className="chart-title">Selection Count by Company</h3>
                    <div style={{ height: '340px', overflowY: 'auto', overflowX: 'hidden' }}>
                        <ResponsiveContainer width="100%" height={companyStats.length * 28 + 80}>
                            <BarChart 
                                layout="vertical"
                            data={companyStats}
                            margin={{ left: 140, right: 30, top: 10, bottom: 10 }}
                            >
                                <CartesianGrid strokeDasharray="3 3" stroke="#e1dfdd" horizontal={false} />
                                <XAxis type="number" tick={{ fontSize: 11, fill: '#605e5c' }} axisLine={{ stroke: '#e1dfdd' }} tickLine={false} />
                                <YAxis 
                                    dataKey="name" 
                                    type="category" 
                                    tick={{ fontSize: 10, fill: '#605e5c', fontWeight: 500 }}
                                    width={135}
                                    tickFormatter={(value) => value.length > 20 ? value.substring(0, 20) + '...' : value}
                                    axisLine={false}
                                    tickLine={false}
                                />
                                <Tooltip 
                                    contentStyle={{ 
                                        backgroundColor: '#ffffff', 
                                        border: '1px solid #e1dfdd',
                                        borderRadius: '4px',
                                        fontSize: '13px',
                                        maxWidth: '300px',
                                        wordWrap: 'break-word'
                                    }}
                                    labelFormatter={(value) => `Company: ${value}`}
                                    formatter={(value: number) => [value, 'Selections']}
                                />
                                <Bar dataKey="selections" fill="#9333ea" radius={[0, 4, 4, 0]} onClick={(data: any) => setSelectedCompany(data?.name)} style={{ cursor: 'pointer' }} />
                            </BarChart>
                        </ResponsiveContainer>
                    </div>
                </div>
            </section>

            {/* Stacked Bar Chart - Company and Branch */}
            <section className="chart-section-full">
                <div className="chart-card-full">
                    <h3 className="chart-title">Selections by Company & Department</h3>
                    <div style={{ overflowX: 'auto', overflowY: 'hidden', width: '100%' }}>
                        <div style={{ minWidth: `${Math.max(1300, companyBranchBreakdown.length * 95)}px` }}>
                            <ResponsiveContainer width="100%" height={750}>
                                <BarChart
                                    data={companyBranchBreakdown.map(item => ({
                                        company: item.company,
                                        ...Object.fromEntries(
                                            allBranches.map(branch => [branch, item.branches[branch] || 0])
                                        )
                                    }))}
                                    margin={{ top: 30, right: 50, left: 90, bottom: 140 }}
                                >
                                    <CartesianGrid strokeDasharray="3 3" stroke="#e1dfdd" vertical={false} />
                                    <XAxis 
                                        dataKey="company" 
                                        angle={-45}
                                        textAnchor="end"
                                        height={200}
                                        tick={{ fontSize: 12, fill: '#1e293b', fontWeight: 500 }}
                                        axisLine={{ stroke: '#cbd5e1' }}
                                        tickLine={false}
                                        interval={0}
                                        dy={8}
                                        tickFormatter={(value) => {
                                            if (typeof value === 'string' && value.length > 22) {
                                                return value.substring(0, 22) + '...';
                                            }
                                            return value;
                                        }}
                                    />
                                    <YAxis 
                                        tick={{ fontSize: 12, fill: '#1e293b', fontWeight: 500 }}
                                        label={{ 
                                            value: 'Number of Selections', 
                                            angle: -90, 
                                            position: 'insideLeft',
                                            offset: 25,
                                            style: { fill: '#1e293b', fontSize: 14, fontWeight: 700, textAnchor: 'middle' } 
                                        }}
                                        axisLine={{ stroke: '#cbd5e1' }}
                                        tickLine={false}
                                        width={100}
                                    />
                                    <Tooltip 
                                        contentStyle={{ 
                                            backgroundColor: '#ffffff', 
                                            border: '1px solid #e1dfdd',
                                            borderRadius: '4px',
                                            fontSize: '13px',
                                            boxShadow: '0 4px 6px rgba(0,0,0,0.1)',
                                            maxWidth: '250px'
                                        }}
                                        labelFormatter={(value) => `Company: ${value}`}
                                        formatter={(value: number, name: string) => [value, `Department: ${name}`]}
                                    />
                                    <Legend 
                                        wrapperStyle={{ 
                                            fontSize: '13px', 
                                            paddingTop: '10px', 
                                            fontWeight: 600,
                                            display: 'flex',
                                            flexWrap: 'wrap',
                                            justifyContent: 'center',
                                            gap: '20px'
                                        }}
                                        iconType="square"
                                        onClick={(e) => {
                                            if (e.dataKey) {
                                                setSelectedBranch(e.dataKey as string);
                                            }
                                        }}
                                        style={{ cursor: 'pointer' }}
                                    />
                                    {allBranches.map((branch, index) => (
                                        <Bar 
                                            key={branch}
                                            dataKey={branch}
                                            stackId="a"
                                            fill={BRANCH_COLORS[branch] || BRANCH_COLOR_ARRAY[index % BRANCH_COLOR_ARRAY.length]}
                                            name={branch}
                                            onClick={() => setSelectedBranch(branch)}
                                            style={{ cursor: 'pointer' }}
                                            radius={index === 0 ? [4, 4, 0, 0] : index === allBranches.length - 1 ? [0, 0, 4, 4] : [0, 0, 0, 0]}
                                        />
                                    ))}
                                </BarChart>
                            </ResponsiveContainer>
                        </div>
                    </div>
                </div>
            </section>
        </div>
    );
}

export default App;
